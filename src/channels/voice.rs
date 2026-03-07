use crate::channels::traits::{Channel, ChannelMessage, SendMessage};
use crate::config::schema::VoiceConfig;
use anyhow::Context as _;
use async_trait::async_trait;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;

/// Local voice channel: microphone capture via cpal + webrtc-vad, WAV via hound,
/// STT and TTS via `uv run ve.py` subprocess. No cloud dependencies.
///
/// Two operating modes:
/// - Terminal (`wake_model_path = None`): records immediately after prompt.
/// - Daemon  (`wake_model_path = Some(_)`): waits for wake word via rustpotter first.
pub struct VoiceChannel {
    ve_py_path: PathBuf,
    voice: String,
    vad_silence_ms: u64,
    wake_model_path: Option<PathBuf>,
    msg_counter: Arc<AtomicU64>,
}

impl VoiceChannel {
    pub fn from_config(cfg: &VoiceConfig) -> Self {
        Self {
            ve_py_path: PathBuf::from(&cfg.ve_py_path),
            voice: cfg.voice.clone(),
            vad_silence_ms: cfg.vad_silence_ms,
            wake_model_path: cfg.wake_model_path.as_deref().map(PathBuf::from),
            msg_counter: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Construct without wake word regardless of config — used for `--voice` terminal mode.
    pub fn from_config_no_wake(cfg: &VoiceConfig) -> Self {
        Self {
            ve_py_path: PathBuf::from(&cfg.ve_py_path),
            voice: cfg.voice.clone(),
            vad_silence_ms: cfg.vad_silence_ms,
            wake_model_path: None,
            msg_counter: Arc::new(AtomicU64::new(0)),
        }
    }

    fn next_id(&self) -> String {
        let n = self.msg_counter.fetch_add(1, Ordering::Relaxed);
        format!("voice-{n}")
    }

    /// Record one utterance from the microphone: open stream, collect VAD-gated frames,
    /// write to a temp WAV, then transcribe via ve.py.
    ///
    /// Records at the device's native sample rate to avoid unsupported-config errors
    /// (macOS typically runs at 44100 or 48000 Hz, not 16 kHz). VAD runs on a
    /// point-decimated 16 kHz view of each frame; the WAV is written at the native
    /// rate because faster-whisper resamples internally.
    async fn record_and_transcribe(&self) -> anyhow::Result<String> {
        use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
        use std::sync::Mutex;

        const VAD_RATE: u32 = 16_000;
        const FRAME_MS: usize = 20; // webrtc-vad requires 10/20/30 ms frames
        // webrtc-vad needs exactly this many 16 kHz samples per frame
        const VAD_FRAME_SAMPLES: usize = (VAD_RATE as usize * FRAME_MS) / 1000; // 320

        let silence_frames: u64 = (self.vad_silence_ms / FRAME_MS as u64).max(1);

        let host = cpal::default_host();
        let device = host
            .default_input_device()
            .context("No default input device")?;

        // Use the device's preferred config (avoids unsupported-stream errors on macOS).
        let native = device
            .default_input_config()
            .context("Could not query default input config")?;
        let native_rate = native.sample_rate().0;
        let native_ch = native.channels() as usize;

        // Native samples (all channels) that make up one 20 ms frame.
        let native_frame_total = (native_rate as usize * FRAME_MS) / 1000 * native_ch;

        let stream_config = cpal::StreamConfig {
            channels: native.channels(),
            sample_rate: native.sample_rate(),
            buffer_size: cpal::BufferSize::Default,
        };

        let silence_frames_c = silence_frames;

        // Spawn a blocking thread to run the cpal stream and VAD gating.
        let handle = tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<i16>> {
            let mut vad = webrtc_vad::Vad::new_with_rate_and_mode(
                webrtc_vad::SampleRate::Rate16kHz,
                webrtc_vad::VadMode::Quality,
            );

            let buf: Arc<Mutex<Vec<i16>>> = Arc::new(Mutex::new(Vec::new()));
            let buf_c = Arc::clone(&buf);

            let stream = device.build_input_stream(
                &stream_config,
                move |data: &[f32], _| {
                    let samples: Vec<i16> = data
                        .iter()
                        .map(|&s| {
                            #[allow(clippy::cast_possible_truncation)]
                            let v = (s * 32767.0).clamp(-32768.0, 32767.0) as i16;
                            v
                        })
                        .collect();
                    buf_c.lock().unwrap().extend_from_slice(&samples);
                },
                |e| tracing::warn!("cpal input error: {e}"),
                None,
            )?;
            stream.play()?;

            // speech stores native-rate multi-channel samples (written verbatim to WAV).
            let mut speech: Vec<i16> = Vec::new();
            let mut silence_count: u64 = 0;
            let mut speech_started = false;

            loop {
                std::thread::sleep(std::time::Duration::from_millis(FRAME_MS as u64));
                let frame: Vec<i16> = {
                    let mut b = buf.lock().unwrap();
                    if b.len() < native_frame_total {
                        continue;
                    }
                    b.drain(..native_frame_total).collect()
                };

                // Point-decimate to produce exactly VAD_FRAME_SAMPLES mono 16 kHz samples.
                // For each output index i, pick the closest input sample on channel 0.
                let vad_frame: Vec<i16> = (0..VAD_FRAME_SAMPLES)
                    .map(|i| {
                        let src = (i * native_rate as usize / VAD_RATE as usize) * native_ch;
                        frame.get(src).copied().unwrap_or(0)
                    })
                    .collect();

                let is_speech = vad.is_voice_segment(&vad_frame).unwrap_or(false);
                if is_speech {
                    speech_started = true;
                    silence_count = 0;
                    speech.extend_from_slice(&frame);
                } else if speech_started {
                    silence_count += 1;
                    speech.extend_from_slice(&frame);
                    if silence_count >= silence_frames_c {
                        break;
                    }
                }
            }
            drop(stream);
            Ok(speech)
        });

        let samples = handle.await??;

        if samples.is_empty() {
            anyhow::bail!("No speech detected");
        }

        // Write WAV at native rate — faster-whisper resamples internally to 16 kHz.
        let wav_file = tempfile::NamedTempFile::with_suffix(".wav")?;
        let wav_path = wav_file.path().to_path_buf();
        {
            let mut writer = hound::WavWriter::create(
                &wav_path,
                hound::WavSpec {
                    channels: native_ch as u16,
                    sample_rate: native_rate,
                    bits_per_sample: 16,
                    sample_format: hound::SampleFormat::Int,
                },
            )?;
            for s in &samples {
                writer.write_sample(*s)?;
            }
            writer.finalize()?;
        }

        // Run ve.py listen --audio <wav_path>.
        let output = tokio::process::Command::new("uv")
            .args([
                "run",
                self.ve_py_path.to_str().context("ve_py_path not UTF-8")?,
                "listen",
                "--audio",
                wav_path.to_str().context("wav_path not UTF-8")?,
            ])
            .output()
            .await
            .context("ve.py listen failed")?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            anyhow::bail!("ve.py listen exited non-zero: {stderr}");
        }

        let transcript = String::from_utf8_lossy(&output.stdout).trim().to_string();
        Ok(transcript)
    }

}

/// Strip markdown syntax so the text is suitable for TTS output.
/// Mirrors the logic in ve.py's `clean_markdown()`.
fn clean_markdown(text: &str) -> String {
    // YAML frontmatter
    let text = if let Some(stripped) = text.strip_prefix("---\n") {
        if let Some(end) = stripped.find("\n---\n") {
            stripped[end + 5..].to_string()
        } else {
            text.to_string()
        }
    } else {
        text.to_string()
    };

    // Code blocks
    let text = remove_pattern(&text, "```", "```", "");
    // Inline code: `code` -> code
    let text = replace_inline(&text, '`', '`');
    // Links: [text](url) -> text
    let text = replace_links(&text);
    // Images: ![alt](url) -> ""
    let text = remove_images(&text);
    // HTML tags
    let text = remove_html_tags(&text);
    // Headings: strip leading #
    let text = remove_headings(&text);
    // Bold/italic
    let text = replace_inline_delim(&text, "**");
    let text = replace_inline_delim(&text, "__");
    let text = replace_inline_delim_single(&text, '*');
    let text = replace_inline_delim_single(&text, '_');
    // List markers
    let text = remove_list_markers(&text);
    // Blockquotes
    let text = remove_blockquotes(&text);
    // Horizontal rules
    let text = remove_hr(&text);
    // Collapse excess blank lines
    let text = collapse_blank_lines(&text);
    // Collapse multiple spaces
    let text: String = text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");

    text.trim().to_string()
}

fn remove_pattern(s: &str, open: &str, close: &str, replacement: &str) -> String {
    let mut result = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(start) = rest.find(open) {
        result.push_str(&rest[..start]);
        let after_open = &rest[start + open.len()..];
        if let Some(end) = after_open.find(close) {
            result.push_str(replacement);
            rest = &after_open[end + close.len()..];
        } else {
            rest = &rest[start..];
            break;
        }
    }
    result.push_str(rest);
    result
}

fn replace_inline(s: &str, open: char, close: char) -> String {
    let mut result = String::with_capacity(s.len());
    let mut chars = s.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        if c == open {
            let rest = &s[i + 1..];
            if let Some(end) = rest.find(close) {
                result.push_str(&rest[..end]);
                // advance chars past the closing delimiter
                let skip_to = i + 1 + end + close.len_utf8();
                while chars.peek().map(|&(j, _)| j < skip_to).unwrap_or(false) {
                    chars.next();
                }
                continue;
            }
        }
        result.push(c);
    }
    result
}

fn replace_links(s: &str) -> String {
    let mut result = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(bracket_start) = rest.find('[') {
        result.push_str(&rest[..bracket_start]);
        let after = &rest[bracket_start + 1..];
        if let Some(bracket_end) = after.find(']') {
            let link_text = &after[..bracket_end];
            let after_bracket = &after[bracket_end + 1..];
            if after_bracket.starts_with('(') {
                if let Some(paren_end) = after_bracket.find(')') {
                    result.push_str(link_text);
                    rest = &after_bracket[paren_end + 1..];
                    continue;
                }
            }
        }
        result.push('[');
        rest = &rest[1..];
    }
    result.push_str(rest);
    result
}

fn remove_images(s: &str) -> String {
    let mut result = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(bang) = rest.find("![") {
        result.push_str(&rest[..bang]);
        let after = &rest[bang + 2..];
        if let Some(bracket_end) = after.find(']') {
            let after_bracket = &after[bracket_end + 1..];
            if after_bracket.starts_with('(') {
                if let Some(paren_end) = after_bracket.find(')') {
                    rest = &after_bracket[paren_end + 1..];
                    continue;
                }
            }
        }
        result.push_str("![");
        rest = &rest[2..];
    }
    result.push_str(rest);
    result
}

fn remove_html_tags(s: &str) -> String {
    remove_pattern(s, "<", ">", "")
}

fn remove_headings(s: &str) -> String {
    s.lines()
        .map(|line| {
            let trimmed = line.trim_start_matches('#');
            if trimmed.len() < line.len() {
                trimmed.trim_start()
            } else {
                line
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn replace_inline_delim(s: &str, delim: &str) -> String {
    let mut result = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(start) = rest.find(delim) {
        result.push_str(&rest[..start]);
        let after_open = &rest[start + delim.len()..];
        if let Some(end) = after_open.find(delim) {
            result.push_str(&after_open[..end]);
            rest = &after_open[end + delim.len()..];
        } else {
            result.push_str(delim);
            rest = &rest[start + delim.len()..];
        }
    }
    result.push_str(rest);
    result
}

fn replace_inline_delim_single(s: &str, delim: char) -> String {
    replace_inline(s, delim, delim)
}

fn remove_list_markers(s: &str) -> String {
    s.lines()
        .map(|line| {
            let stripped = line.trim_start();
            if let Some(rest) = stripped
                .strip_prefix("- ")
                .or_else(|| stripped.strip_prefix("* "))
                .or_else(|| stripped.strip_prefix("+ "))
            {
                rest
            } else {
                line
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn remove_blockquotes(s: &str) -> String {
    s.lines()
        .map(|line| {
            line.trim_start()
                .strip_prefix("> ")
                .unwrap_or(line)
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn remove_hr(s: &str) -> String {
    s.lines()
        .filter(|line| {
            let t = line.trim();
            !(t.len() >= 3 && t.chars().all(|c| c == '-' || c == '*' || c == '_'))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn collapse_blank_lines(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut blank_count = 0usize;
    for line in s.lines() {
        if line.trim().is_empty() {
            blank_count += 1;
            if blank_count <= 2 {
                out.push('\n');
            }
        } else {
            blank_count = 0;
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[async_trait]
impl Channel for VoiceChannel {
    fn name(&self) -> &str {
        "voice"
    }

    /// Listen loop: wait for wake word (daemon) or prompt immediately (terminal),
    /// record utterance, transcribe, send to agent.
    async fn listen(&self, tx: mpsc::Sender<ChannelMessage>) -> anyhow::Result<()> {
        if self.wake_model_path.is_some() {
            // Wake word support requires rustpotter, which is not yet compiled in.
            // rustpotter v3 depends on candle-core which has a rand version conflict.
            // TODO: add a channel-voice-wakeword feature once the rand tree is resolved.
            anyhow::bail!(
                "Voice daemon wake word is not yet supported in this build. \
                 Use `zeroclaw agent --voice` (no wake_model_path) for terminal voice mode."
            );
        }

        loop {
            println!("Listening... (Ctrl+C to exit)");

            let transcript = match self.record_and_transcribe().await {
                Ok(t) if t.is_empty() => {
                    tracing::debug!("Voice: empty transcript, skipping");
                    continue;
                }
                Ok(t) => t,
                Err(e) => {
                    tracing::warn!("Voice: transcription error: {e}");
                    continue;
                }
            };

            tracing::debug!(transcript = %transcript, "Voice: transcript ready");

            let msg = ChannelMessage {
                id: self.next_id(),
                sender: "voice".to_string(),
                reply_target: "voice".to_string(),
                content: transcript,
                channel: "voice".to_string(),
                timestamp: unix_now(),
                thread_ts: None,
            };

            if tx.send(msg).await.is_err() {
                // Receiver dropped — agent shut down.
                break;
            }
        }
        Ok(())
    }

    /// Speak the agent response via `uv run ve.py speak`.
    async fn send(&self, message: &SendMessage) -> anyhow::Result<()> {
        let text = clean_markdown(&message.content);
        if text.is_empty() {
            return Ok(());
        }

        let status = tokio::process::Command::new("uv")
            .args([
                "run",
                self.ve_py_path.to_str().context("ve_py_path not UTF-8")?,
                "speak",
                &text,
                "-v",
                &self.voice,
            ])
            .status()
            .await
            .context("ve.py speak failed")?;

        if !status.success() {
            tracing::warn!("ve.py speak exited with status: {status}");
        }
        Ok(())
    }

    async fn health_check(&self) -> bool {
        self.ve_py_path.exists()
    }
}
