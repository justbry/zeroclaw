use crate::channels::traits::{Channel, ChannelMessage, SendMessage};
use crate::config::schema::VoiceConfig;
use anyhow::Context as _;
use async_trait::async_trait;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;

/// Compiled, runnable tract-onnx model plan (as returned by `into_runnable()` on TypedModel).
#[cfg(feature = "channel-voice-wakeword")]
type KwsRunnable = tract_onnx::prelude::SimplePlan<
    tract_onnx::prelude::TypedFact,
    Box<dyn tract_onnx::prelude::TypedOp>,
    tract_onnx::prelude::Graph<
        tract_onnx::prelude::TypedFact,
        Box<dyn tract_onnx::prelude::TypedOp>,
    >,
>;

/// Three-model OpenWakeWord inference pipeline.
///
/// - `mel`:   raw 16 kHz PCM → mel spectrogram frames
/// - `embed`: mel frames → 96-dim embedding
/// - `cls`:   recent embeddings → wake probability score
#[cfg(feature = "channel-voice-wakeword")]
struct WakeWordModels {
    mel: KwsRunnable,
    embed: KwsRunnable,
    cls: KwsRunnable,
}

#[cfg(feature = "channel-voice-wakeword")]
impl WakeWordModels {
    fn load(dir: &std::path::Path, classifier: &str) -> anyhow::Result<Self> {
        use tract_onnx::prelude::*;
        let mel = tract_onnx::onnx()
            .model_for_path(dir.join("melspectrogram.onnx"))
            .context("Failed to load melspectrogram.onnx")?
            .into_optimized()
            .context("melspectrogram.onnx optimization failed")?
            .into_runnable()
            .context("melspectrogram.onnx runnable conversion failed")?;
        let embed = tract_onnx::onnx()
            .model_for_path(dir.join("embedding_model.onnx"))
            .context("Failed to load embedding_model.onnx")?
            .into_optimized()
            .context("embedding_model.onnx optimization failed")?
            .into_runnable()
            .context("embedding_model.onnx runnable conversion failed")?;
        let cls = tract_onnx::onnx()
            .model_for_path(dir.join(classifier))
            .with_context(|| format!("Failed to load classifier {classifier}"))?
            .into_optimized()
            .with_context(|| format!("{classifier} optimization failed"))?
            .into_runnable()
            .with_context(|| format!("{classifier} runnable conversion failed"))?;
        Ok(Self { mel, embed, cls })
    }
}

/// Local voice channel: microphone capture via cpal + webrtc-vad, WAV via hound,
/// STT via whisper-rs in-process, TTS via macOS `say`. No cloud dependencies.
///
/// Two operating modes:
/// - Terminal (`wake_model_path = None`): records immediately after prompt.
/// - Daemon  (`wake_model_path = Some(_)`): waits for OpenWakeWord wake word first.
///
/// With `channel-voice-whisper` feature: STT uses whisper-rs in-process (model loaded at startup).
/// With `channel-voice-wakeword` feature: wake word detection via tract-onnx + OWW ONNX models.
/// With `use_system_tts = true` on macOS: TTS uses `say` subprocess.
pub struct VoiceChannel {
    voice: String,
    vad_silence_ms: u64,
    wake_model_path: Option<PathBuf>,
    use_system_tts: bool,
    say_voice: Option<String>,
    msg_counter: Arc<AtomicU64>,
    #[cfg(feature = "channel-voice-whisper")]
    whisper_ctx: Arc<whisper_rs::WhisperContext>,
    /// Pre-created state keeps Metal/GPU buffers alive across utterances (avoids ~10s reinit).
    #[cfg(feature = "channel-voice-whisper")]
    whisper_state: Arc<parking_lot::Mutex<whisper_rs::WhisperState>>,
    /// Loaded OpenWakeWord ONNX models (Some when wake_model_path is set, None otherwise).
    #[cfg(feature = "channel-voice-wakeword")]
    kws_models: Option<Arc<WakeWordModels>>,
    /// Score threshold for wake word detection (0.0–1.0).
    #[cfg(feature = "channel-voice-wakeword")]
    wake_score_threshold: f32,
    /// Gain applied to mic audio before OWW mel inference.
    #[cfg(feature = "channel-voice-wakeword")]
    wake_audio_gain: f32,
    /// Consecutive frames above threshold required to trigger.
    #[cfg(feature = "channel-voice-wakeword")]
    wake_trigger_streak: u32,
    /// Wake word phrase shown in logs and startup message (e.g. "hey claw").
    #[cfg(feature = "channel-voice-wakeword")]
    wake_word: String,
    /// Classifier filename within wake_model_path (e.g. "hey_claw.onnx").
    #[cfg(feature = "channel-voice-wakeword")]
    wake_classifier: String,
    /// Set to `true` while the agent is speaking (TTS in flight). Prevents
    /// wake word re-arming during TTS playback and suppresses echo-triggered
    /// wakeups inside the OWW classifier loop.
    #[cfg(feature = "channel-voice-wakeword")]
    agent_busy: Arc<std::sync::atomic::AtomicBool>,
    /// True after the first successful mic amplitude check — suppresses per-turn repetition.
    #[cfg(feature = "channel-voice-wakeword")]
    mic_startup_logged: Arc<std::sync::atomic::AtomicBool>,
}

impl VoiceChannel {
    pub fn from_config(cfg: &VoiceConfig) -> Self {
        #[cfg(feature = "channel-voice-whisper")]
        let (whisper_ctx, whisper_state) = Self::load_whisper(cfg);
        let chan = Self {
            voice: cfg.voice.clone(),
            vad_silence_ms: cfg.vad_silence_ms,
            wake_model_path: cfg.wake_model_path.as_deref().map(PathBuf::from),
            use_system_tts: cfg.use_system_tts,
            say_voice: cfg.say_voice.clone(),
            msg_counter: Arc::new(AtomicU64::new(0)),
            #[cfg(feature = "channel-voice-whisper")]
            whisper_ctx,
            #[cfg(feature = "channel-voice-whisper")]
            whisper_state,
            #[cfg(feature = "channel-voice-wakeword")]
            kws_models: cfg.wake_model_path.as_deref().map(|p| {
                Arc::new(
                    WakeWordModels::load(std::path::Path::new(p), &cfg.wake_classifier)
                        .expect("Failed to load OpenWakeWord ONNX models — check wake_model_path and wake_classifier"),
                )
            }),
            #[cfg(feature = "channel-voice-wakeword")]
            wake_score_threshold: cfg.wake_score_threshold,
            #[cfg(feature = "channel-voice-wakeword")]
            wake_audio_gain: cfg.wake_audio_gain,
            #[cfg(feature = "channel-voice-wakeword")]
            wake_trigger_streak: cfg.wake_trigger_streak,
            #[cfg(feature = "channel-voice-wakeword")]
            wake_word: cfg.wake_word.clone(),
            #[cfg(feature = "channel-voice-wakeword")]
            wake_classifier: cfg.wake_classifier.clone(),
            #[cfg(feature = "channel-voice-wakeword")]
            agent_busy: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            #[cfg(feature = "channel-voice-wakeword")]
            mic_startup_logged: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        };
        tracing::info!(
            tts = if cfg.use_system_tts { "system-say" } else { "none" },
            say_voice = ?cfg.say_voice,
            vad_silence_ms = cfg.vad_silence_ms,
            wake_word = ?cfg.wake_word,
            "voice channel config"
        );
        chan
    }

    #[cfg(feature = "channel-voice-whisper")]
    const WHISPER_DEFAULT_MODEL_URL: &'static str =
        "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin";
    #[cfg(feature = "channel-voice-whisper")]
    const WHISPER_DEFAULT_MODEL_NAME: &'static str = "ggml-base.en.bin";

    #[cfg(feature = "channel-voice-whisper")]
    fn ensure_whisper_model(configured_path: Option<&str>) -> anyhow::Result<PathBuf> {
        use std::io::{Read, Write};

        // Configured path exists - use it immediately, no download.
        if let Some(p) = configured_path {
            let path = PathBuf::from(p);
            if path.exists() {
                return Ok(path);
            }
            // Configured but missing - will download to that path below.
        }

        // Resolve target path.
        let target = match configured_path {
            Some(p) => PathBuf::from(p),
            None => directories::UserDirs::new()
                .map(|u| u.home_dir().to_path_buf())
                .context("Could not find home directory")?
                .join(".zeroclaw/models/whisper")
                .join(Self::WHISPER_DEFAULT_MODEL_NAME),
        };

        // Create parent directory.
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent).with_context(|| {
                format!("Failed to create model cache dir: {}", parent.display())
            })?;
        }

        // Download with progress logging.
        tracing::info!(
            path = %target.display(),
            "whisper: model not found, downloading {}",
            Self::WHISPER_DEFAULT_MODEL_NAME
        );
        let client = reqwest::blocking::Client::builder()
            .user_agent(concat!("zeroclaw/", env!("CARGO_PKG_VERSION")))
            .build()?;
        let mut response = client
            .get(Self::WHISPER_DEFAULT_MODEL_URL)
            .send()
            .context("whisper: model download request failed")?
            .error_for_status()
            .context("whisper: model download returned error status")?;

        // Write to temp file in same dir, then atomic rename on completion.
        let parent = target.parent().unwrap_or(std::path::Path::new("."));
        let mut tmp = tempfile::NamedTempFile::new_in(parent)
            .context("whisper: failed to create temp file for model download")?;
        let mut written: u64 = 0;
        let mut last_logged: u64 = 0;
        let chunk_log: u64 = 10 * 1024 * 1024; // log every 10 MB
        let mut buf = vec![0u8; 65536];
        loop {
            let n = response
                .read(&mut buf)
                .context("whisper: failed to read model download response")?;
            if n == 0 {
                break;
            }
            tmp.write_all(&buf[..n])
                .context("whisper: failed to write model file")?;
            written += n as u64;
            if written - last_logged >= chunk_log {
                tracing::info!(
                    downloaded_mb = written / 1_048_576,
                    "whisper: downloading model..."
                );
                last_logged = written;
            }
        }

        tmp.persist(&target)
            .context("whisper: failed to persist downloaded model")?;

        tracing::info!(
            path = %target.display(),
            size_mb = written / 1_048_576,
            "whisper: model download complete"
        );
        Ok(target)
    }

    #[cfg(feature = "channel-voice-whisper")]
    fn load_whisper(
        cfg: &VoiceConfig,
    ) -> (
        Arc<whisper_rs::WhisperContext>,
        Arc<parking_lot::Mutex<whisper_rs::WhisperState>>,
    ) {
        let model_path = Self::ensure_whisper_model(cfg.whisper_model_path.as_deref())
            .expect("Failed to obtain whisper model");
        let ctx = Arc::new(
            whisper_rs::WhisperContext::new_with_params(
                model_path
                    .to_str()
                    .expect("whisper model path is not valid UTF-8"),
                whisper_rs::WhisperContextParameters::default(),
            )
            .expect("Failed to load whisper model"),
        );
        let state = ctx
            .create_state()
            .expect("Failed to create whisper state — GPU init failed");
        (ctx, Arc::new(parking_lot::Mutex::new(state)))
    }

    fn next_id(&self) -> String {
        let n = self.msg_counter.fetch_add(1, Ordering::Relaxed);
        format!("voice-{n}")
    }

    /// Passive listen loop: streams 16 kHz audio through the OpenWakeWord 3-model pipeline
    /// (mel → embed → classifier) in 80 ms frames until the classifier score exceeds 0.5.
    ///
    /// Model I/O shapes (OWW v0.5.1 ONNX exports):
    ///   `melspectrogram.onnx`  : [1, 1280] f32 → [1, n_frames, 32] f32
    ///   `embedding_model.onnx` : [1, 76, 32, 1] f32 → [1, 1, 1, 96] f32
    ///   `hey_jarvis_v0.1.onnx` : [1, 16, 96] f32 → [1, 1] f32
    #[cfg(feature = "channel-voice-wakeword")]
    async fn listen_for_wake_word(&self, models: &Arc<WakeWordModels>) -> anyhow::Result<()> {
        use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
        use std::sync::Mutex;
        use tract_onnx::prelude::*;

        tracing::trace!(
            wake_word = %self.wake_word,
            score_threshold = format!("{:.3}", self.wake_score_threshold),
            audio_gain = self.wake_audio_gain,
            "kws: listening for wake word"
        );

        // 80 ms of audio at 16 kHz — minimum input frame for OWW mel model.
        const KWS_RATE: u32 = 16_000;
        const KWS_CHUNK: usize = 1280; // 80 ms × 16 kHz
                                       // Rolling window sizes required by the pre-trained OWW models.
        const MEL_WINDOW: usize = 76; // embedding model context
        const CLS_WINDOW: usize = 16; // classifier context
        let score_threshold = self.wake_score_threshold;
        let audio_gain = self.wake_audio_gain;
        let trigger_streak = self.wake_trigger_streak;
        let models = Arc::clone(models);
        let agent_busy = Arc::clone(&self.agent_busy);
        let mic_startup_logged = Arc::clone(&self.mic_startup_logged);

        let host = cpal::default_host();
        let device = host
            .default_input_device()
            .context("No default input device")?;
        let native = device
            .default_input_config()
            .context("Could not query default input config")?;

        tokio::task::spawn_blocking(move || -> anyhow::Result<()> {
            let buf: Arc<Mutex<Vec<i16>>> = Arc::new(Mutex::new(Vec::new()));

            // Try to open the stream at exactly 16 kHz mono — the native OWW sample rate.
            // `supported_input_configs()` can report 16 kHz as supported even when the
            // device is locked to 48 kHz by another app; actually building the stream is
            // the only reliable probe. Fall back to the native rate on failure.
            let native_rate = native.sample_rate().0;
            let native_ch = native.channels() as usize;
            let f32_to_i16 = |bc: Arc<Mutex<Vec<i16>>>| {
                move |data: &[f32], _: &cpal::InputCallbackInfo| {
                    let samples: Vec<i16> = data
                        .iter()
                        .map(|&s| {
                            // clamped before cast — truncation is intentional
                            #[allow(clippy::cast_possible_truncation)]
                            let v = (s * 32767.0).clamp(-32768.0, 32767.0) as i16;
                            v
                        })
                        .collect();
                    bc.lock().unwrap().extend_from_slice(&samples);
                }
            };
            let (stream, capture_rate, capture_ch) = {
                let cfg_16k = cpal::StreamConfig {
                    channels: 1,
                    sample_rate: cpal::SampleRate(KWS_RATE),
                    buffer_size: cpal::BufferSize::Default,
                };
                match device.build_input_stream(
                    &cfg_16k,
                    f32_to_i16(Arc::clone(&buf)),
                    |e| tracing::warn!("cpal kws input error: {e}"),
                    None,
                ) {
                    Ok(s) => (s, KWS_RATE, 1usize),
                    Err(_) => {
                        let cfg_native = cpal::StreamConfig {
                            channels: native.channels(),
                            sample_rate: native.sample_rate(),
                            buffer_size: cpal::BufferSize::Default,
                        };
                        let s = device
                            .build_input_stream(
                                &cfg_native,
                                f32_to_i16(Arc::clone(&buf)),
                                |e| tracing::warn!("cpal kws input error: {e}"),
                                None,
                            )
                            .context("Failed to open cpal input stream for wake word")?;
                        (s, native_rate, native_ch)
                    }
                }
            };
            let direct_16k = capture_rate == KWS_RATE && capture_ch == 1;
            let chunk_native =
                KWS_CHUNK * capture_rate as usize / KWS_RATE as usize * capture_ch;
            tracing::trace!(
                direct_16k,
                capture_rate,
                capture_ch,
                chunk_native,
                "kws: audio capture config"
            );
            stream
                .play()
                .context("Failed to start cpal input stream for wake word")?;

            // Build a sinc resampler for the fallback path (native rate → 16 kHz).
            // rubato::SincFixedIn resamples a fixed number of input frames to a
            // proportional number of output frames in one call, with no aliasing.
            // Only constructed when we couldn't open the stream at native 16 kHz.
            let mut resampler: Option<rubato::SincFixedIn<f32>> = if !direct_16k {
                let params = rubato::SincInterpolationParameters {
                    sinc_len: 64,
                    f_cutoff: 0.95,
                    interpolation: rubato::SincInterpolationType::Linear,
                    oversampling_factor: 16,
                    window: rubato::WindowFunction::BlackmanHarris2,
                };
                // chunk_native mono samples in → KWS_CHUNK samples out
                // ratio = output / input = KWS_RATE / capture_rate
                let ratio = KWS_RATE as f64 / capture_rate as f64;
                let rs = rubato::SincFixedIn::<f32>::new(
                    ratio,
                    2.0,
                    params,
                    chunk_native / capture_ch, // mono input frames
                    1,
                )
                .context("kws: failed to create sinc resampler")?;
                Some(rs)
            } else {
                None
            };

            // Rolling buffers accumulate context required by each OWW model stage.
            let mut mel_buf: Vec<Vec<f32>> = Vec::with_capacity(MEL_WINDOW + 8);
            let mut embed_buf: Vec<Vec<f32>> = Vec::with_capacity(CLS_WINDOW + 1);
            let mut frame_idx: u64 = 0;
            // Consecutive frames above threshold required to trigger — filters single-frame
            // noise spikes while adding only ~32ms latency to real wake word bursts.
            let mut above_threshold_streak: u32 = 0;
            // Noise floor tracking: accumulate scores below 0.01 and log avg every ~10s.
            // Each frame is 80ms, so 125 frames ≈ 10s.
            const NOISE_LOG_FRAMES: u64 = 125;
            let mut noise_sum: f32 = 0.0;
            let mut noise_count: u64 = 0;
            let mut stream_paused = false;

            loop {
                std::thread::sleep(std::time::Duration::from_millis(20));

                if agent_busy.load(Ordering::Acquire) {
                    if !stream_paused {
                        stream.pause().ok();
                        buf.lock().unwrap().clear();
                        above_threshold_streak = 0;
                        mel_buf.clear();
                        embed_buf.clear();
                        frame_idx = 0;
                        noise_sum = 0.0;
                        noise_count = 0;
                        stream_paused = true;
                        tracing::debug!("kws: stream paused (TTS active)");
                    }
                    continue;
                }
                if stream_paused {
                    stream.play().ok();
                    stream_paused = false;
                    tracing::debug!("kws: stream resumed");
                }

                let chunk: Vec<i16> = {
                    let mut b = buf.lock().unwrap();
                    if b.len() < chunk_native {
                        continue;
                    }
                    b.drain(..chunk_native).collect()
                };

                // Convert captured audio to 16 kHz mono f32 for the OWW mel model.
                // OWW expects raw int16 amplitude ([-32768, 32767]), NOT [-1, 1].
                // Apply gain to compensate for quiet mic levels: OWW was trained on audio
                // with typical speech peaks of ~5000–20000 in int16 range; laptop mics
                // captured via cpal often give peaks of ~200–500 (−30 dB below training).
                // Configurable via wake_audio_gain in config.toml (default 50.0).
                let kws_samples: Vec<f32> = if capture_rate == KWS_RATE && capture_ch == 1 {
                    // Direct 16 kHz mono — no resampling needed.
                    chunk
                        .iter()
                        .map(|&s| (s as f32 * audio_gain).clamp(-32767.0, 32767.0))
                        .collect()
                } else if let Some(ref mut rs) = resampler {
                    use rubato::Resampler as _; // trait in scope for rs.process()
                    // Mix multi-channel i16 samples down to mono f32 in cpal's [-1, 1] range,
                    // then resample from native rate to 16 kHz using the sinc filter.
                    let mono_in: Vec<f32> = chunk
                        .chunks(capture_ch)
                        .map(|frame| {
                            frame.iter().map(|&s| s as f32).sum::<f32>()
                                / capture_ch as f32
                                / 32768.0
                        })
                        .collect();
                    let resampled = rs
                        .process(&[mono_in], None)
                        .context("kws: sinc resampler failed")?;
                    let ch0 = resampled.into_iter().next().unwrap_or_default();
                    // Convert back to int16 scale and apply gain.
                    let mut out: Vec<f32> = ch0
                        .iter()
                        .take(KWS_CHUNK)
                        .map(|&s| (s * 32768.0 * audio_gain).clamp(-32767.0, 32767.0))
                        .collect();
                    out.resize(KWS_CHUNK, 0.0);
                    out
                } else {
                    // Fallback: point-decimate to 16 kHz mono (should not be reached
                    // because resampler is always Some when !direct_16k).
                    let step = capture_rate as usize / KWS_RATE as usize;
                    (0..KWS_CHUNK)
                        .map(|i| {
                            let s = chunk
                                .get(i * step * capture_ch)
                                .copied()
                                .unwrap_or(0) as f32;
                            (s * audio_gain).clamp(-32767.0, 32767.0)
                        })
                        .collect()
                };

                // One-shot startup diagnostics: confirm audio amplitude scale on first chunk.
                if frame_idx == 0 && !mic_startup_logged.load(Ordering::Acquire) {
                    mic_startup_logged.store(true, Ordering::Release);
                    let peak = kws_samples.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                    let clipped = kws_samples.iter().filter(|&&v| v.abs() >= 32700.0).count();
                    let clip_pct = clipped as f32 / kws_samples.len() as f32 * 100.0;
                    if peak >= 32700.0 {
                        tracing::warn!(
                            peak,
                            clip_pct,
                            "kws: first chunk already clipping — gain is too high, lower wake_audio_gain in config"
                        );
                    } else {
                        tracing::debug!(peak, clip_pct, "kws: mic ok");
                    }
                }
                frame_idx += 1;

                // --- mel spectrogram model ---
                let mel_in: Tensor =
                    tract_ndarray::Array2::from_shape_vec((1, KWS_CHUNK), kws_samples)
                        .context("kws: mel input shape error")?
                        .into();
                let mel_out = models
                    .mel
                    .run(tvec![mel_in.into()])
                    .context("kws: mel inference failed")?;
                let mel_view = mel_out[0]
                    .to_array_view::<f32>()
                    .context("kws: mel output not f32")?;
                // OWW v0.5.1 melspectrogram.onnx outputs [1, 1, n_frames, 32].
                // Also handle [1, n_frames, 32] and [n_frames, 32] defensively.
                let shape = mel_view.shape();
                let (n_frames, n_bins) = match mel_view.ndim() {
                    4 => (shape[2], shape[3]), // [1, 1, n_frames, n_bins]
                    3 => (shape[1], shape[2]), // [1, n_frames, n_bins]
                    2 => (shape[0], shape[1]), // [n_frames, n_bins]
                    n => anyhow::bail!("kws: unexpected mel output ndim={n}"),
                };
                // Run embed+cls per mel frame (not per chunk) to match OWW's per-frame
                // temporal resolution. Each mel frame is ~16ms; the classifier needs
                // 16 embeddings × 16ms ≈ 256ms of context for "hey jarvis" detection.
                for f in 0..n_frames {
                    let frame: Vec<f32> = (0..n_bins)
                        .map(|b| match mel_view.ndim() {
                            4 => mel_view[[0, 0, f, b]],
                            3 => mel_view[[0, f, b]],
                            _ => mel_view[[f, b]],
                        })
                        .collect();
                    // Normalize mel frame to zero-mean, unit-variance — required by OWW
                    // embedding model, which was trained on normalized mel input.
                    let mean = frame.iter().sum::<f32>() / frame.len() as f32;
                    let variance = frame.iter().map(|&x| (x - mean).powi(2)).sum::<f32>()
                        / frame.len() as f32;
                    let std_dev = variance.sqrt() + 1e-9;
                    let frame: Vec<f32> = frame.iter().map(|&x| (x - mean) / std_dev).collect();
                    mel_buf.push(frame);
                    if mel_buf.len() > MEL_WINDOW {
                        mel_buf.drain(..mel_buf.len() - MEL_WINDOW);
                    }
                    if mel_buf.len() < MEL_WINDOW {
                        continue;
                    }

                    // --- embedding model ---
                    let n_bins_e = mel_buf[0].len();
                    let embed_data: Vec<f32> =
                        mel_buf.iter().flat_map(|r| r.iter().copied()).collect();
                    let embed_in: Tensor = tract_ndarray::Array4::from_shape_vec(
                        (1, MEL_WINDOW, n_bins_e, 1),
                        embed_data,
                    )
                    .context("kws: embed input shape error")?
                    .into();
                    let embed_out = models
                        .embed
                        .run(tvec![embed_in.into()])
                        .context("kws: embed inference failed")?;
                    let embed_view = embed_out[0]
                        .to_array_view::<f32>()
                        .context("kws: embed output not f32")?;
                    embed_buf.push(embed_view.iter().copied().collect());
                    if embed_buf.len() > CLS_WINDOW {
                        embed_buf.drain(..embed_buf.len() - CLS_WINDOW);
                    }
                    if embed_buf.len() < CLS_WINDOW {
                        continue;
                    }

                    // --- classifier ---
                    let embed_dims = embed_buf[0].len();
                    let cls_data: Vec<f32> =
                        embed_buf.iter().flat_map(|r| r.iter().copied()).collect();
                    let cls_in: Tensor =
                        tract_ndarray::Array3::from_shape_vec((1, CLS_WINDOW, embed_dims), cls_data)
                            .context("kws: cls input shape error")?
                            .into();
                    let cls_out = models
                        .cls
                        .run(tvec![cls_in.into()])
                        .context("kws: cls inference failed")?;
                    let cls_view = cls_out[0]
                        .to_array_view::<f32>()
                        .context("kws: cls output not f32")?;
                    let score = cls_view.iter().copied().next().unwrap_or(0.0);
                    if score > 0.01 {
                        tracing::debug!(score = format!("{:.3}", score), "kws score");
                    } else {
                        noise_sum += score;
                        noise_count += 1;
                        if noise_count >= NOISE_LOG_FRAMES {
                            let avg = noise_sum / noise_count as f32;
                            tracing::trace!(noise_avg = avg, threshold = score_threshold, "kws: noise floor");
                            noise_sum = 0.0;
                            noise_count = 0;
                        }
                    }
                    if score > score_threshold {
                        above_threshold_streak += 1;
                        if above_threshold_streak >= trigger_streak {
                            return Ok(());
                        }
                    } else {
                        above_threshold_streak = 0;
                    }
                }
            }
        })
        .await
        .context("kws: blocking thread panicked")?
    }

    /// Record one utterance from the microphone: open stream, collect VAD-gated frames,
    /// write to a temp WAV, then transcribe via whisper-rs.
    ///
    /// Records at the device's native sample rate to avoid unsupported-config errors
    /// (macOS typically runs at 44100 or 48000 Hz, not 16 kHz). VAD runs on a
    /// point-decimated 16 kHz view of each frame; the WAV is written at the native
    /// rate because faster-whisper resamples internally.
    async fn record_and_transcribe(&self) -> anyhow::Result<String> {
        use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
        use std::sync::Mutex;
        use std::time::Instant;

        let fn_start = Instant::now();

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
        // Returns (native-rate speech samples, 16kHz mono whisper buffer).
        // The whisper buffer is only populated when channel-voice-whisper is enabled.
        let handle =
            tokio::task::spawn_blocking(move || -> anyhow::Result<(Vec<i16>, Vec<i16>)> {
                let t0 = Instant::now();
                let mut vad = webrtc_vad::Vad::new_with_rate_and_mode(
                    webrtc_vad::SampleRate::Rate16kHz,
                    webrtc_vad::VadMode::VeryAggressive,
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
                tracing::debug!(
                    stream_open_ms = t0.elapsed().as_millis(),
                    "vad: stream ready"
                );

                // speech stores native-rate multi-channel samples (written verbatim to WAV).
                let mut speech: Vec<i16> = Vec::new();
                // whisper_buf collects 16kHz mono i16 frames for in-process STT.
                #[cfg(feature = "channel-voice-whisper")]
                let mut whisper_buf: Vec<i16> = Vec::new();
                #[cfg(not(feature = "channel-voice-whisper"))]
                let whisper_buf: Vec<i16> = Vec::new();
                let mut silence_count: u64 = 0;
                let mut speech_started = false;
                let mut speech_frame_count: u64 = 0; // frames classified as speech
                let mut frame_count: u64 = 0;
                // Overwritten on the first speech frame detected by VAD.
                let mut utterance_start = Instant::now();
                // Minimum sustained speech frames before we accept the utterance.
                // 10 frames = 200 ms — filters out noise spikes that whisper transcribes as "".
                const MIN_SPEECH_FRAMES: u64 = 10;

                loop {
                    std::thread::sleep(std::time::Duration::from_millis(FRAME_MS as u64));
                    let frame: Vec<i16> = {
                        let mut b = buf.lock().unwrap();
                        if b.len() < native_frame_total {
                            continue;
                        }
                        b.drain(..native_frame_total).collect()
                    };

                    frame_count += 1;

                    // Point-decimate to produce exactly VAD_FRAME_SAMPLES mono 16 kHz samples.
                    // For each output index i, pick the closest input sample on channel 0.
                    let vad_frame: Vec<i16> = (0..VAD_FRAME_SAMPLES)
                        .map(|i| {
                            let src = (i * native_rate as usize / VAD_RATE as usize) * native_ch;
                            frame.get(src).copied().unwrap_or(0)
                        })
                        .collect();

                    // Energy gate: frames below this peak are treated as silence regardless of VAD.
                    // Filters out ambient noise (peaks ~50–150) while passing real speech (300+).
                    const MIN_SPEECH_PEAK: u16 = 300;
                    let peak = vad_frame
                        .iter()
                        .map(|s| s.unsigned_abs())
                        .max()
                        .unwrap_or(0);
                    let is_speech = peak >= MIN_SPEECH_PEAK
                        && vad.is_voice_segment(&vad_frame).unwrap_or(false);
                    // Log every 100 frames (~2s) so the user can see mic activity.
                    if frame_count % 100 == 0 {
                        tracing::debug!(frame = frame_count, is_speech, peak, "vad frame");
                    }
                    if is_speech {
                        if !speech_started {
                            tracing::debug!(
                                wait_for_speech_ms = t0.elapsed().as_millis(),
                                "vad: first speech frame"
                            );
                            utterance_start = Instant::now();
                        }
                        speech_started = true;
                        silence_count = 0;
                        speech_frame_count += 1;
                        speech.extend_from_slice(&frame);
                        #[cfg(feature = "channel-voice-whisper")]
                        whisper_buf.extend_from_slice(&vad_frame);
                    } else if speech_started {
                        silence_count += 1;
                        speech.extend_from_slice(&frame);
                        if silence_count >= silence_frames_c {
                            if speech_frame_count < MIN_SPEECH_FRAMES {
                                // Too short — likely noise. Reset and keep listening.
                                tracing::debug!(
                                    speech_frames = speech_frame_count,
                                    "utterance too short, discarding (likely noise)"
                                );
                                speech.clear();
                                #[cfg(feature = "channel-voice-whisper")]
                                whisper_buf.clear();
                                silence_count = 0;
                                speech_started = false;
                                speech_frame_count = 0;
                            } else {
                                tracing::debug!(
                                    speech_ms = utterance_start.elapsed().as_millis(),
                                    silence_tail_ms = silence_count * FRAME_MS as u64,
                                    total_record_ms = t0.elapsed().as_millis(),
                                    "vad: utterance complete"
                                );
                                break;
                            }
                        }
                    }
                }
                drop(stream);
                Ok((speech, whisper_buf))
            });

        let (samples, _whisper_buf) = handle.await??;
        tracing::debug!(
            record_total_ms = fn_start.elapsed().as_millis(),
            "vad: recording complete"
        );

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

        // In-process STT via whisper-rs (model + GPU state warm at startup, no cold-start).
        #[cfg(feature = "channel-voice-whisper")]
        {
            let whisper_buf = _whisper_buf;
            let mut audio_f32 = vec![0.0f32; whisper_buf.len()];
            whisper_rs::convert_integer_to_float_audio(&whisper_buf, &mut audio_f32)
                .context("whisper: i16→f32 conversion failed")?;
            let mut params =
                whisper_rs::FullParams::new(whisper_rs::SamplingStrategy::Greedy { best_of: 1 });
            params.set_language(Some("en"));
            let audio_duration_ms = whisper_buf.len() as u64 * 1000 / VAD_RATE as u64;
            tracing::debug!(audio_duration_ms, "whisper: starting inference");
            let t_whisper = Instant::now();
            let mut state = self.whisper_state.lock();
            state
                .full(params, &audio_f32)
                .context("whisper: inference failed")?;
            let n = state.full_n_segments();
            let mut transcript = String::new();
            for i in 0..n {
                if let Some(seg) = state.get_segment(i) {
                    if let Ok(text) = seg.to_str() {
                        transcript.push_str(text.trim());
                        transcript.push(' ');
                    }
                }
            }
            tracing::debug!(
                whisper_ms = t_whisper.elapsed().as_millis(),
                total_ms = fn_start.elapsed().as_millis(),
                "whisper transcript ready"
            );
            return Ok(transcript.trim().to_string());
        }

        anyhow::bail!("no STT backend available (build with channel-voice-whisper)")
    }
}

/// Strip markdown syntax so the text is suitable for TTS output.
/// Strips markdown syntax so the text is suitable for TTS output.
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
    let text: String = text.split_whitespace().collect::<Vec<_>>().join(" ");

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
        // after points past the '[' (always 1 ASCII byte — safe to +1).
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
        // No valid link syntax — emit the '[' and advance past it.
        result.push('[');
        rest = after; // after == &rest[bracket_start + 1..], already past '['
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
        .map(|line| line.trim_start().strip_prefix("> ").unwrap_or(line))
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

/// Returns true for Whisper transcripts that represent silence or noise rather than speech.
fn is_whisper_noise(t: &str) -> bool {
    // Whisper emits these special tokens when there is no real speech.
    matches!(t.trim(), "[BLANK_AUDIO]" | "[NOISE]" | "(NOISE)" | "(BLANK_AUDIO)")
        || t.trim().starts_with("[MUSIC")
        || t.trim().starts_with("(MUSIC")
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
            #[cfg(feature = "channel-voice-wakeword")]
            {
                loop {
                    println!("Waiting for wake word: \"{}\"...", self.wake_word);
                    let models = self.kws_models.as_ref().context(
                        "Wake word models not loaded — check wake_model_path points to an OWW model directory",
                    )?;
                    self.listen_for_wake_word(models).await?;

                    let transcript = match self.record_and_transcribe().await {
                        Ok(t) if t.is_empty() || is_whisper_noise(&t) => {
                            tracing::debug!(
                                transcript = %t,
                                "Voice: blank/noise transcript after wake word, re-listening"
                            );
                            continue;
                        }
                        Ok(t) => t,
                        Err(e) => {
                            tracing::warn!("Voice: transcription error after wake word: {e}");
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
                        break;
                    }
                    // Enforce sequential turn-taking: block re-arming wake word detection
                    // until TTS playback finishes. Prevents speaker echo from queuing a
                    // spurious utterance while the reply is still in progress.
                    while self.agent_busy.load(Ordering::Acquire) {
                        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                    }
                }
                return Ok(());
            }
            #[cfg(not(feature = "channel-voice-wakeword"))]
            anyhow::bail!(
                "Voice daemon wake word requires --features channel-voice-wakeword build. \
                 Rebuild with: cargo build --features channel-voice-wakeword"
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

    /// Speak the agent response via macOS `say` (requires `use_system_tts = true`).
    async fn send(&self, message: &SendMessage) -> anyhow::Result<()> {
        let text = clean_markdown(&message.content);
        if text.is_empty() {
            return Ok(());
        }

        #[cfg(feature = "channel-voice-wakeword")]
        self.agent_busy.store(true, Ordering::Release);

        // macOS system TTS via `say` — near-instant, no model load cost.
        #[cfg(target_os = "macos")]
        if self.use_system_tts {
            let mut cmd = tokio::process::Command::new("say");
            if let Some(ref v) = self.say_voice {
                cmd.args(["-v", v.as_str()]);
            }
            cmd.arg(&text);
            let tts_start = std::time::Instant::now();
            let say_result = cmd.status().await.context("say TTS failed");
            let tts_secs = format!("{:.1}", tts_start.elapsed().as_secs_f64());
            #[cfg(feature = "channel-voice-wakeword")]
            self.agent_busy.store(false, Ordering::Release);
            let status = say_result?;
            if !status.success() {
                tracing::warn!("say exited non-zero: {status}");
            }
            tracing::debug!(tts_secs, "tts: say complete");
            return Ok(());
        }

        #[cfg(feature = "channel-voice-wakeword")]
        self.agent_busy.store(false, Ordering::Release);

        tracing::warn!("TTS skipped: use_system_tts is false but ve.py backend is removed; set use_system_tts = true");
        Ok(())
    }

    async fn health_check(&self) -> bool {
        true
    }
}
