
import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import "./style.css";

// ------------------------------------------
// Vaani AI Configuration
// ------------------------------------------

const BITRATES = [2, 4, 8, 16];

const MODE_NAMES = {
  2: "Ultra Low",
  4: "Low",
  8: "Standard",
  16: "High Quality"
};

function isVaiFile(file) {
  return file?.name.toLowerCase().endsWith(".vai") || false;
}

function formatNumber(value, digits = 2) {
  if (typeof value !== "number") {
    return "—";
  }

  return value.toFixed(digits);
}

// ------------------------------------------
// Convert microphone samples into WAV
// ------------------------------------------

function wavFile(samples, rate) {
  const buffer = new ArrayBuffer(
    44 + samples.length * 2
  );

  const view = new DataView(buffer);

  function writeText(offset, text) {
    for (let i = 0; i < text.length; i++) {
      view.setUint8(
        offset + i,
        text.charCodeAt(i)
      );
    }
  }

  writeText(0, "RIFF");

  view.setUint32(
    4,
    36 + samples.length * 2,
    true
  );

  writeText(8, "WAVE");
  writeText(12, "fmt ");

  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, rate, true);
  view.setUint32(28, rate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);

  writeText(36, "data");

  view.setUint32(
    40,
    samples.length * 2,
    true
  );

  for (let i = 0; i < samples.length; i++) {
    const value = Math.max(
      -1,
      Math.min(1, samples[i])
    );

    view.setInt16(
      44 + i * 2,
      value * 32767,
      true
    );
  }

  return new File(
    [buffer],
    "recording.wav",
    { type: "audio/wav" }
  );
}

// ------------------------------------------
// Main Application
// ------------------------------------------


// Smooth progress bar shown while the backend works.
// The backend does not report progress, so this is an estimate: it eases
// toward 92% while waiting and jumps to 100% when the answer arrives.
function ProgressBar({ active, decoding }) {
  const [pct, setPct] = useState(0);
  const [visible, setVisible] = useState(false);
  const wasActive = useRef(false);

  useEffect(() => {
    if (active) {
      wasActive.current = true;
      setVisible(true);
      setPct(4);
      const id = setInterval(() => {
        setPct((p) => p + (92 - p) * 0.035);
      }, 120);
      return () => clearInterval(id);
    }
    if (wasActive.current) {
      wasActive.current = false;
      setPct(100);
      const t = setTimeout(() => { setVisible(false); setPct(0); }, 900);
      return () => clearTimeout(t);
    }
  }, [active]);

  if (!visible) return null;

  const steps = decoding
    ? ["Reading .vai file", "Unpacking latent", "Decoding spectrogram", "Rebuilding sound"]
    : ["Reading audio", "Making spectrogram", "Compressing latent", "Rebuilding sound"];
  const stage = pct >= 100 ? steps.length : Math.min(steps.length - 1, Math.floor(pct / 25));

  return (
    <div className="progress" role="progressbar" aria-valuemin="0" aria-valuemax="100"
         aria-valuenow={Math.round(pct)}>
      <div className="progress-track">
        <div className={"progress-fill" + (pct >= 100 ? " done" : "")}
             style={{ width: `${pct}%` }} />
      </div>
      <div className="progress-row">
        <span>{pct >= 100 ? "Done" : steps[stage] + "…"}</span>
        <strong>{Math.round(pct)}%</strong>
      </div>
    </div>
  );
}

function CodecLab() {
  const [file, setFile] = useState(null);
  const [url, setUrl] = useState("");

  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const [health, setHealth] = useState(null);

  const [selectedBitrate, setSelectedBitrate] = useState(8);

  const [duration, setDuration] = useState(0);
  const [dragging, setDragging] = useState(false);

  const [recording, setRecording] = useState(false);
  const [requestingMic, setRequestingMic] = useState(false);

  const canvas = useRef(null);
  const recordingRef = useRef(null);

  const decoding = isVaiFile(file);

  const availableBitrates = health?.bitrates || [];

  const backendReady =
    health?.checkpoint_present === true;

  // ----------------------------------------
  // Check backend connection
  // ----------------------------------------

  useEffect(() => {
    let cancelled = false;

    async function checkBackend() {
      try {
        const response = await fetch("/api/health");

        if (!response.ok) {
          throw new Error("Backend unavailable");
        }

        const data = await response.json();

        if (cancelled) {
          return;
        }

        setHealth(data);

        // Select 8 kbps by default when available.
        // Otherwise choose the first available mode.
        if (
          data.bitrates?.length > 0 &&
          !data.bitrates.includes(8)
        ) {
          setSelectedBitrate(data.bitrates[0]);
        }
      } catch (err) {
        if (!cancelled) {
          setError(
            "Cannot connect to Vaani AI. " +
            "Start the Python backend first."
          );
        }
      }
    }

    checkBackend();

    return () => {
      cancelled = true;
      recordingRef.current?.stop(true);
    };
  }, []);

  // ----------------------------------------
  // Audio preview and waveform
  // ----------------------------------------

  useEffect(() => {
    const c = canvas.current;
    const ctx = c?.getContext("2d");

    if (c && ctx) {
      ctx.clearRect(0, 0, c.width, c.height);
    }

    if (!file || isVaiFile(file)) {
      setUrl("");
      setDuration(0);
      return;
    }

    const objectUrl = URL.createObjectURL(file);
    setUrl(objectUrl);

    const context = new AudioContext();
    let cancelled = false;

    async function drawWaveform() {
      try {
        const data = await file.arrayBuffer();

        const audio = await context.decodeAudioData(
          data
        );

        if (cancelled || !c || !ctx) {
          return;
        }

        setDuration(audio.duration);

        const values = audio.getChannelData(0);

        ctx.clearRect(
          0,
          0,
          c.width,
          c.height
        );

        ctx.fillStyle = "#b6a0ff";

        for (let x = 0; x < c.width; x += 3) {
          const start = Math.floor(
            (x / c.width) * values.length
          );

          const end = Math.min(
            values.length,
            Math.max(
              start + 1,
              Math.floor(
                ((x + 3) / c.width) * values.length
              )
            )
          );

          let peak = 0;

          for (let i = start; i < end; i++) {
            peak = Math.max(
              peak,
              Math.abs(values[i])
            );
          }

          const height = Math.max(
            2,
            peak * c.height
          );

          ctx.fillRect(
            x,
            (c.height - height) / 2,
            1,
            height
          );
        }
      } catch (err) {
        console.warn(
          "Waveform preview unavailable:",
          err
        );
      }
    }

    drawWaveform();

    return () => {
      cancelled = true;

      URL.revokeObjectURL(objectUrl);

      context.close().catch(() => {});
    };
  }, [file]);

  // ----------------------------------------
  // File selection
  // ----------------------------------------

  function choose(value) {
    setFile(value);
    setResult(null);
    setError("");
  }

  // ----------------------------------------
  // Microphone recording
  // ----------------------------------------

  async function startRecording() {
    setError("");
    setRequestingMic(true);

    let stream;
    let context;

    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error(
          "Microphone recording is not available."
        );
      }

      stream = await navigator.mediaDevices.getUserMedia({
        audio: true
      });

      context = new AudioContext();

      await context.resume();

      const source = context.createMediaStreamSource(
        stream
      );

      // Capture uncompressed audio samples.
      const processor = context.createScriptProcessor(
        4096,
        1,
        1
      );

      const chunks = [];

      let size = 0;
      let stopped = false;

      processor.onaudioprocess = (event) => {
        if (stopped) {
          return;
        }

        const chunk = event.inputBuffer
          .getChannelData(0)
          .slice();

        chunks.push(chunk);
        size += chunk.length;
      };

      source.connect(processor);
      processor.connect(context.destination);

      // Automatically stop after 29 seconds.
      const timer = setTimeout(() => {
        recordingRef.current?.stop();
      }, 29000);

      recordingRef.current = {
        stop: (discard = false) => {
          if (stopped) {
            return;
          }

          stopped = true;

          clearTimeout(timer);

          processor.disconnect();
          source.disconnect();

          stream.getTracks().forEach((track) => {
            track.stop();
          });

          if (!discard && size > 0) {
            const samples = new Float32Array(size);

            let offset = 0;

            for (const chunk of chunks) {
              samples.set(chunk, offset);
              offset += chunk.length;
            }

            choose(
              wavFile(samples, context.sampleRate)
            );
          }

          context.close().catch(() => {});

          if (!discard) {
            setRecording(false);
          }

          recordingRef.current = null;
        }
      };

      setRecording(true);
    } catch (err) {
      stream?.getTracks().forEach((track) => {
        track.stop();
      });

      context?.close().catch(() => {});

      setError(
        err.message || "Microphone access failed."
      );
    } finally {
      setRequestingMic(false);
    }
  }

  // ----------------------------------------
  // Select compression bitrate
  // ----------------------------------------

  function selectBitrate(rate) {
    if (!availableBitrates.includes(rate)) {
      return;
    }

    setSelectedBitrate(rate);
    setResult(null);
    setError("");
  }

  // ----------------------------------------
  // Compress or decompress
  // ----------------------------------------

  async function processFile() {
    if (!file || busy) {
      return;
    }

    setBusy(true);
    setResult(null);
    setError("");

    try {
      if (file.size > 20 * 1024 * 1024) {
        throw new Error(
          "The selected file exceeds 20 MB."
        );
      }

      const data = new FormData();

      data.append("file", file);

      if (!decoding) {
        data.append(
          "bitrate",
          String(selectedBitrate)
        );
      }

      const endpoint = decoding
        ? "/api/decode"
        : "/api/process";

      const response = await fetch(endpoint, {
        method: "POST",
        body: data
      });

      let body;

      try {
        body = await response.json();
      } catch {
        throw new Error(
          "The backend returned an invalid response."
        );
      }

      if (!response.ok) {
        let message = "Processing failed.";

        if (typeof body.detail === "string") {
          message = body.detail;
        }

        throw new Error(message);
      }

      setResult(body);
    } catch (err) {
      setError(
        err.message || "An unexpected error occurred."
      );
    } finally {
      setBusy(false);
    }
  }

  // ----------------------------------------
  // User interface
  // ----------------------------------------

  return (
    <>
      <main className="fade">

        {/* Introduction */}

        <div className="intro">

          <p className="eyebrow">
            HINDI · INDIAN ENGLISH
          </p>

          <h1>
            A smaller file.
            <br />
            <span>A voice worth keeping.</span>
          </h1>

          <p>
            Experience neural speech compression.
            Record, compress, and reconstruct speech
            while choosing the balance between
            audio quality and file size.
          </p>

        </div>

        {/* Backend status */}

        <div className="notice">
          {health?.notice ||
            "Connect the local backend to begin."}
        </div>

        <div className="grid">

          {/* LEFT PANEL */}

          <section className="panel">

            <div className="panel-title">
              <h2>Your recording</h2>
              <span>1–30 seconds</span>
            </div>

            {/* File upload */}

            <label
              className={dragging ? "upload drag" : "upload"}
              onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
              onDragLeave={() => setDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragging(false);
                if (!busy && !recording && e.dataTransfer.files[0]) {
                  choose(e.dataTransfer.files[0]);
                }
              }}
            >

              <strong>
                {file
                  ? file.name
                  : dragging
                    ? "Drop it here"
                    : "Choose or drag an audio / .vai file"}
              </strong>

              <span>
                WAV, FLAC, OGG or VAI · up to 20 MB
              </span>

              <input
                type="file"
                accept=".wav,.flac,.ogg,.vai"
                disabled={busy || recording}
                onChange={(event) => {
                  choose(
                    event.target.files[0] || null
                  );
                }}
              />

            </label>

            {/* Microphone */}

            <button
              className="secondary"
              disabled={busy || requestingMic}
              onClick={() => {
                if (recording) {
                  recordingRef.current?.stop();
                } else {
                  startRecording();
                }
              }}
            >
              {requestingMic
                ? "Waiting for microphone permission…"
                : recording
                  ? "Stop recording"
                  : "Record with microphone"}
            </button>

            {/* Waveform */}

            <canvas
              ref={canvas}
              width="700"
              height="110"
              aria-label="Waveform of selected audio"
            />

            {/* Original audio playback */}

            {url && !decoding && (
              <audio
                controls
                src={url}
              />
            )}

            {/* Compression options */}

            <h3>Compression budget</h3>

            <div className="rates">

              {BITRATES.map((rate) => {

                const available =
                  availableBitrates.includes(rate);

                return (
                  <button
                    key={rate}
                    type="button"
                    className={
                      rate === selectedBitrate
                        ? "selected"
                        : ""
                    }
                    disabled={
                      !available ||
                      busy ||
                      recording ||
                      decoding
                    }
                    title={
                      available
                        ? MODE_NAMES[rate]
                        : "Model unavailable"
                    }
                    onClick={() => selectBitrate(rate)}
                  >
                    {rate}
                    <small>kbps</small>
                    {duration > 0 && !decoding && (
                      <small className="est">
                        ≈ {((rate * 1000 / 8) * duration / 1024).toFixed(1)} KB
                      </small>
                    )}
                  </button>
                );
              })}

            </div>

            {/* Selected compression mode */}

            <p className="muted">

              {decoding
                ? (
                  "Vaani AI automatically identifies " +
                  "the correct codec when decoding a .vai file."
                )
                : (
                  <>
                    <strong>
                      {MODE_NAMES[selectedBitrate]}
                    </strong>
                    {" — "}
                    {selectedBitrate} kbps maximum bitrate.
                    Lower bitrates produce smaller files
                    but may reduce speech intelligibility.
                  </>
                )
              }

            </p>

            {/* Process button */}

            <button
              className="primary"
              disabled={
                !file ||
                busy ||
                recording ||
                requestingMic ||
                !backendReady ||
                (!decoding &&
                  !availableBitrates.includes(
                    selectedBitrate
                  ))
              }
              onClick={processFile}
            >
              {busy
                ? decoding
                  ? "Decompressing speech…"
                  : "Compressing speech…"
                : decoding
                  ? "Decode VAI file"
                  : "Compress and reconstruct"}
            </button>

            <ProgressBar active={busy} decoding={decoding} />

            {/* Errors */}

            {error && (
              <p role="alert" className="error">
                {error}
              </p>
            )}

          </section>

          {/* RIGHT PANEL */}

          <section className="panel">

            <div className="panel-title">
              <h2>Reconstruction</h2>
              <span>Neural Speech Codec</span>
            </div>

            {result ? (
              <>

                <p className="eyebrow">
                  READY TO COMPARE
                </p>

                {/* Reconstructed speech */}

                <h3>Reconstructed audio</h3>

                <audio
                  key={result.reconstructed_audio_url}
                  controls
                  src={result.reconstructed_audio_url}
                />

                {/* Original speech */}

                {result.original_audio_url && (
                  <>
                    <h3>Original reference</h3>

                    <audio
                      controls
                      src={result.original_audio_url}
                    />
                  </>
                )}

                {/* Compression mode */}

                <h3>
                  Compression mode: {result.codec}
                </h3>

                {/* Compression statistics */}

                <div className="stats">

                  <div>
                    <span>Measured bitrate</span>
                    <strong>
                      {formatNumber(
                        result.actual_bitrate_kbps,
                        3
                      )} kbps
                    </strong>
                  </div>

                  <div>
                    <span>Compressed size</span>
                    <strong>
                      {result.compressed_size_bytes} B
                    </strong>
                  </div>

                  <div>
                    <span>Processing time</span>
                    <strong>
                      {formatNumber(
                        result.processing_time_seconds
                      )} s
                    </strong>
                  </div>

                  <div>
                    <span>WAV / VAI ratio</span>
                    <strong>
                      {result.compression_ratio
                        ? formatNumber(
                            result.compression_ratio,
                            1
                          ) + "×"
                        : "—"}
                    </strong>
                  </div>

                  <div>
                    <span>Audio duration</span>
                    <strong>
                      {formatNumber(
                        result.duration_seconds
                      )} s
                    </strong>
                  </div>

                  <div>
                    <span>Codec</span>
                    <strong>
                      {result.codec}
                    </strong>
                  </div>

                </div>

                {/* Downloads */}

                <div className="downloads">

                  {result.compressed_file_url && (
                    <a
                      href={result.compressed_file_url}
                      download="compressed.vai"
                    >
                      Download .vai
                    </a>
                  )}

                  <a
                    href={result.reconstructed_audio_url}
                    download="reconstructed.wav"
                  >
                    Download WAV
                  </a>

                </div>

                {/* Spectral error */}

                {result.log_mel_mse != null && (
                  <p className="muted">
                    Log-Mel MSE:{" "}
                    {formatNumber(
                      result.log_mel_mse,
                      4
                    )}
                    . Spectral error does not directly
                    measure speech intelligibility.
                  </p>
                )}

                {/* Quality information */}

                {result.quality_status && (
                  <p className="muted">
                    {result.quality_status}
                  </p>
                )}

              </>
            ) : (

              <div className="empty">

                <div>◖)))</div>

                <h3>
                  Hear what the model keeps
                </h3>

                <p>
                  Your reconstructed speech,
                  measured bitrate, compression ratio,
                  and downloadable files will appear here.
                </p>

              </div>

            )}

          </section>

        </div>

      </main>
    </>
  );
}

// ------------------------------------------
// Small SVG charts (no extra libraries)
// ------------------------------------------

const COLORS = ["#c7afff", "#6fd3c0", "#ffb86b", "#ff7a90"];

// Line chart: validation MSE for every epoch, one line per model.
// Click a legend item to hide / show that model.
function LossChart({ models }) {
  const [hidden, setHidden] = useState([]);
  const [hover, setHover] = useState(null);

  const W = 640, H = 300, L = 56, R = 16, T = 16, B = 36;

  const shown = models.filter(
    (m) => !hidden.includes(m.folder) && m.epochs.length > 0
  );

  const allValues = shown.flatMap((m) => m.validation_mse);
  const maxY = allValues.length ? Math.max(...allValues) * 1.05 : 0.01;
  const minY = allValues.length ? Math.min(...allValues) * 0.9 : 0;
  const maxEpoch = Math.max(10, ...models.map((m) => m.epochs.length));

  const x = (epoch) => L + ((epoch - 1) / (maxEpoch - 1)) * (W - L - R);
  const y = (v) => T + (1 - (v - minY) / (maxY - minY)) * (H - T - B);

  function toggle(folder) {
    setHidden((old) =>
      old.includes(folder) ? old.filter((f) => f !== folder) : [...old, folder]
    );
  }

  const ticks = [0, 0.25, 0.5, 0.75, 1].map((p) => minY + p * (maxY - minY));

  return (
    <div>
      <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img"
           aria-label="Validation MSE per epoch">
        {ticks.map((t) => (
          <g key={t}>
            <line x1={L} x2={W - R} y1={y(t)} y2={y(t)} className="grid-line" />
            <text x={L - 8} y={y(t) + 4} textAnchor="end" className="axis">
              {t.toFixed(4)}
            </text>
          </g>
        ))}

        {Array.from({ length: maxEpoch }, (_, i) => i + 1).map((e) => (
          <text key={e} x={x(e)} y={H - 12} textAnchor="middle" className="axis">
            {e}
          </text>
        ))}

        {models.map((m, i) => {
          if (hidden.includes(m.folder) || m.epochs.length === 0) return null;
          const points = m.epochs
            .map((e, k) => `${x(e)},${y(m.validation_mse[k])}`)
            .join(" ");
          return (
            <g key={m.folder}>
              <polyline points={points} fill="none" stroke={COLORS[i]}
                        strokeWidth="2.5" strokeLinejoin="round" />
              {m.epochs.map((e, k) => (
                <circle key={e} cx={x(e)} cy={y(m.validation_mse[k])} r="5"
                        fill={COLORS[i]} className="dot"
                        onMouseEnter={() => setHover({
                          label: m.label, epoch: e,
                          value: m.validation_mse[k],
                          cx: x(e), cy: y(m.validation_mse[k])
                        })}
                        onMouseLeave={() => setHover(null)} />
              ))}
            </g>
          );
        })}

        {hover && (
          <g pointerEvents="none">
            <rect x={Math.min(hover.cx + 10, W - 190)} y={Math.max(hover.cy - 50, 4)}
                  width="180" height="42" rx="6" className="tip" />
            <text x={Math.min(hover.cx + 18, W - 182)} y={Math.max(hover.cy - 32, 22)}
                  className="tip-text">{hover.label}</text>
            <text x={Math.min(hover.cx + 18, W - 182)} y={Math.max(hover.cy - 16, 38)}
                  className="tip-text">
              epoch {hover.epoch}: {hover.value.toFixed(5)}
            </text>
          </g>
        )}

        <text x={14} y={H / 2} transform={`rotate(-90 14 ${H / 2})`}
              textAnchor="middle" className="axis">validation MSE</text>
      </svg>

      <div className="legend">
        {models.map((m, i) => (
          <button key={m.folder} type="button"
                  className={hidden.includes(m.folder) ? "legend-item off" : "legend-item"}
                  onClick={() => toggle(m.folder)}>
            <span className="swatch" style={{ background: COLORS[i] }} />
            {m.label}
          </button>
        ))}
      </div>
    </div>
  );
}

// Horizontal bars. Each row: label, value, optional second line.
function Bars({ rows, unit = "", digits = 4 }) {
  const max = Math.max(...rows.map((r) => r.value), 1e-9);
  return (
    <div className="bars">
      {rows.map((r, i) => (
        <div key={r.label} className="bar-row">
          <div className="bar-label">{r.label}</div>
          <div className="bar-track">
            <div className="bar-fill"
                 style={{
                   width: `${(r.value / max) * 100}%`,
                   background: r.color || COLORS[i % COLORS.length]
                 }} />
          </div>
          <div className="bar-value">{r.value.toFixed(digits)}{unit}</div>
        </div>
      ))}
    </div>
  );
}

// ------------------------------------------
// Tab 2: Model performance
// ------------------------------------------

// Real round-trip results measured on one 8 second Hindi test clip.
const MEASURED = [
  { budget: 2, real: 1.94, mse: 0.0062, model: "low_rate_full" },
  { budget: 4, real: 3.86, mse: 0.0054, model: "low_rate_full" },
  { budget: 8, real: 7.70, mse: 0.0031, model: "model_3ch_full" },
  { budget: 16, real: 15.38, mse: 0.0024, model: "high_rate_full" }
];


// Log-log chart: error against payload, autoencoder vs PCA
function RDChart({ rows }) {
  const W = 520, H = 280, L = 56, R = 16, T = 16, B = 44;
  const xs = rows.map((r) => (r.bytes * 8) / 1000);
  const all = rows.flatMap((r) => [r.ae_mse, r.pca_mse]);
  const lx = (v) => Math.log(v);
  const x0 = lx(Math.min(...xs) * 0.8), x1 = lx(Math.max(...xs) * 1.25);
  const y0 = lx(Math.min(...all) * 0.8), y1 = lx(Math.max(...all) * 1.25);
  const X = (v) => L + ((lx(v) - x0) / (x1 - x0)) * (W - L - R);
  const Y = (v) => T + (1 - (lx(v) - y0) / (y1 - y0)) * (H - T - B);
  const [tip, setTip] = useState(null);
  const line = (key) => rows.map((r, i) => `${i ? "L" : "M"}${X(xs[i])},${Y(r[key])}`).join(" ");
  const yTicks = [0.003, 0.005, 0.01, 0.02].filter((v) => lx(v) > y0 && lx(v) < y1);

  return (
    <div className="chart-wrap">
      <svg viewBox={`0 0 ${W} ${H}`} className="chart" onMouseLeave={() => setTip(null)}>
        {yTicks.map((v) => (
          <g key={v}>
            <line x1={L} x2={W - R} y1={Y(v)} y2={Y(v)} className="grid-line" />
            <text x={L - 8} y={Y(v) + 4} textAnchor="end" className="tick">{v}</text>
          </g>
        ))}
        {xs.map((v) => (
          <text key={v} x={X(v)} y={H - B + 18} textAnchor="middle" className="tick">{v.toFixed(2)}</text>
        ))}
        <text x={(L + W - R) / 2} y={H - 6} textAnchor="middle" className="tick">payload per 1-second window (kbit)</text>
        <text transform={`translate(14 ${(T + H - B) / 2}) rotate(-90)`} textAnchor="middle" className="tick">test MSE (log scale)</text>
        <path d={line("pca_mse")} fill="none" stroke={COLORS[2]} strokeWidth="2" strokeDasharray="5 4" />
        <path d={line("ae_mse")} fill="none" stroke={COLORS[1]} strokeWidth="2.5" />
        {rows.map((r, i) => (
          <g key={r.folder}>
            <circle cx={X(xs[i])} cy={Y(r.pca_mse)} r="5" fill={COLORS[2]}
                    onMouseEnter={() => setTip({ x: X(xs[i]), y: Y(r.pca_mse), t: `PCA · ${r.label}: ${r.pca_mse}` })} />
            <circle cx={X(xs[i])} cy={Y(r.ae_mse)} r="5.5" fill={COLORS[1]}
                    onMouseEnter={() => setTip({ x: X(xs[i]), y: Y(r.ae_mse), t: `Autoencoder · ${r.label}: ${r.ae_mse}` })} />
          </g>
        ))}
        {tip && (
          <g>
            <rect x={Math.min(tip.x + 8, W - 210)} y={Math.max(tip.y - 30, 2)} width="200" height="22" rx="5" className="tip-box" />
            <text x={Math.min(tip.x + 16, W - 202)} y={Math.max(tip.y - 15, 17)} className="tip-text">{tip.t}</text>
          </g>
        )}
      </svg>
      <div className="legend">
        <span><i style={{ background: COLORS[1] }} /> CNN autoencoder</span>
        <span><i style={{ background: COLORS[2] }} /> PCA (same values and bits)</span>
      </div>
    </div>
  );
}

// Hindi vs English error at each bitrate budget
function LangBars({ rows }) {
  const budgets = [...new Set(rows.map((r) => r.budget))];
  const max = Math.max(...rows.map((r) => r.mse));
  const get = (lang, b) => rows.find((r) => r.language === lang && r.budget === b);
  return (
    <div className="groups">
      {budgets.map((b) => (
        <div key={b} className="group">
          <div className="group-bars">
            {["hindi", "english"].map((lang, i) => {
              const r = get(lang, b);
              return (
                <div key={lang} className="gbar" title={`${lang}, ${b} kbps: ${r.mse} (${r.files} files)`}
                     style={{ height: `${(r.mse / max) * 100}%`, background: COLORS[i] }}>
                  <em>{r.mse.toFixed(4)}</em>
                </div>
              );
            })}
          </div>
          <span>{b} kbps</span>
        </div>
      ))}
      <div className="legend glegend">
        <span><i style={{ background: COLORS[0] }} /> Hindi</span>
        <span><i style={{ background: COLORS[1] }} /> Indian English</span>
      </div>
    </div>
  );
}

function EvaluationSection({ ev, models }) {
  if (!ev) return null;
  const w = ev.window_level;
  const gain = (r) => ((1 - r.ae_mse / r.pca_mse) * 100);
  const bestGain = w.reduce((a, b) => (gain(a) > gain(b) ? a : b));
  const hi = ev.file_level.filter((r) => r.language === "hindi");
  const en = ev.file_level.filter((r) => r.language === "english");
  const avg = (a) => a.reduce((s, r) => s + r.mse, 0) / a.length;
  const gap = ((avg(en) / avg(hi) - 1) * 100);

  const curves = models.filter((m) => m.validation_mse.length).map((m) => {
    const v = m.validation_mse, t = m.train_mse;
    const bestIdx = v.indexOf(Math.min(...v));
    return { label: m.label, first: v[0], last: v[v.length - 1], best: bestIdx + 1,
             drop: (1 - v[v.length - 1] / v[0]) * 100,
             gap: t.length ? v[v.length - 1] - t[t.length - 1] : 0 };
  });

  return (
    <>
      <div className="intro compact">
        <p className="eyebrow">MEASURED ON THE TEST SET</p>
        <p>
          {ev.test_windows.toLocaleString()} one-second windows the models never saw.
          Guessing the average spectrogram gives MSE {ev.mean_baseline_mse}; R² says how much
          of that error each model removes.
        </p>
      </div>

      <div className="cards">
        <div className="card"><span>Best R²</span><strong>{Math.max(...w.map((r) => r.ae_r2))}%</strong></div>
        <div className="card"><span>Lowest test MSE</span><strong>{Math.min(...w.map((r) => r.ae_mse))}</strong></div>
        <div className="card"><span>Best gain over PCA</span><strong>{gain(bestGain).toFixed(0)}%</strong></div>
        <div className="card"><span>Compression vs raw 256 kbps</span><strong>up to {(ev.raw_kbps / ev.file_level[0].real_kbps).toFixed(0)}×</strong></div>
      </div>

      <div className="grid">
        <section className="panel">
          <div className="panel-title"><h2>Error vs payload</h2><span>hover the dots</span></div>
          <RDChart rows={w} />
          <p className="muted">
            At every size the autoencoder beats PCA given the same number of values and bits;
            the gap is largest at the smallest size ({gain(w[0]).toFixed(0)}% lower error).
          </p>
        </section>

        <section className="panel">
          <div className="panel-title"><h2>Hindi vs Indian English</h2><span>real .vai round trips</span></div>
          <LangBars rows={ev.file_level} />
          <p className="muted">
            English is about {gap.toFixed(0)}% harder than Hindi on average here. The training
            set is almost balanced, so the gap more likely comes from the recordings than from the data split.
          </p>
        </section>
      </div>

      <section className="panel wide">
        <div className="panel-title"><h2>Accuracy of every model</h2><span>autoencoder vs PCA baseline</span></div>
        <div className="table-scroll">
          <table className="table">
            <thead>
              <tr>
                <th>Model</th><th>Latent</th><th>Bits</th><th>Packet</th>
                <th>AE MSE</th><th>AE R²</th><th>PCA MSE</th><th>PCA R²</th><th>AE gain</th>
              </tr>
            </thead>
            <tbody>
              {w.map((r) => (
                <tr key={r.folder}>
                  <td>{r.label}</td>
                  <td>{r.channels} ch ({r.values} values)</td>
                  <td>{r.bits}</td>
                  <td>{r.bytes} B</td>
                  <td><strong>{r.ae_mse}</strong></td>
                  <td>{r.ae_r2}%</td>
                  <td>{r.pca_mse}</td>
                  <td>{r.pca_r2}%</td>
                  <td>{gain(r).toFixed(0)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="panel wide">
        <div className="panel-title"><h2>Full pipeline per bitrate budget</h2><span>.vai file → decode → compare</span></div>
        <div className="table-scroll">
          <table className="table">
            <thead>
              <tr><th>Language</th><th>Budget</th><th>Real bitrate</th><th>Compression</th><th>Mel MSE</th><th>Files</th></tr>
            </thead>
            <tbody>
              {ev.file_level.map((r) => (
                <tr key={r.language + r.budget}>
                  <td>{r.language}</td>
                  <td>{r.budget} kbps</td>
                  <td>{r.real_kbps.toFixed(2)} kbps</td>
                  <td>{(ev.raw_kbps / r.real_kbps).toFixed(0)}×</td>
                  <td>{r.mse.toFixed(5)}</td>
                  <td>{r.files}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="panel wide">
        <div className="panel-title"><h2>Training behaviour</h2><span>from each model's history.csv</span></div>
        <div className="table-scroll">
          <table className="table">
            <thead>
              <tr><th>Model</th><th>Val MSE epoch 1</th><th>Val MSE epoch 10</th><th>Improvement</th><th>Best epoch</th><th>Val − train</th></tr>
            </thead>
            <tbody>
              {curves.map((c) => (
                <tr key={c.label}>
                  <td>{c.label}</td>
                  <td>{c.first.toFixed(4)}</td>
                  <td>{c.last.toFixed(4)}</td>
                  <td>{c.drop.toFixed(0)}%</td>
                  <td>{c.best}</td>
                  <td>{c.gap >= 0 ? "+" : ""}{c.gap.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="muted">
          A small gap between validation and training error means the model is not over-fitting.
        </p>
      </section>

      <section className="panel wide">
        <div className="panel-title"><h2>How to read these numbers</h2><span>{ev.source}</span></div>
        <ul className="notes">{ev.notes.map((n) => <li key={n}>{n}</li>)}</ul>
      </section>
    </>
  );
}

function Performance({ data, failed }) {
  if (failed) return <p className="error">Could not load analytics. Is the backend running?</p>;
  if (!data) return <p className="muted">Loading…</p>;

  const finals = data.models
    .filter((m) => m.validation_mse.length)
    .map((m) => ({
      label: m.label,
      value: m.validation_mse[m.validation_mse.length - 1]
    }));

  const best = finals.reduce((a, b) => (a.value < b.value ? a : b), finals[0]);

  return (
    <main className="fade">
      <div className="intro">
        <p className="eyebrow">MODEL PERFORMANCE</p>
        <h1>How well does it <span>rebuild speech?</span></h1>
        <p>
          The model is an autoencoder, so it is trained without labels:
          the input spectrogram is also the target. The score is MSE
          (mean squared error) between the original and rebuilt spectrogram.
          Lower is better.
        </p>
      </div>

      <div className="cards">
        <div className="card"><span>Models trained</span><strong>{finals.length}</strong></div>
        <div className="card"><span>Best validation MSE</span>
          <strong>{best ? best.value.toFixed(4) : "—"}</strong></div>
        <div className="card"><span>Epochs per model</span><strong>10</strong></div>
        <div className="card"><span>Parameters (each)</span><strong>≈ 20 k</strong></div>
      </div>

      <div className="grid">
        <section className="panel">
          <div className="panel-title"><h2>Learning curves</h2>
            <span>click the legend to hide a line</span></div>
          <LossChart models={data.models} />
          <p className="muted">
            Every curve is still going down at epoch 10, so training for
            more epochs would improve the scores further.
          </p>
        </section>

        <section className="panel">
          <div className="panel-title"><h2>Final validation MSE</h2>
            <span>lower is better</span></div>
          <Bars rows={finals} digits={4} />
          <p className="muted">
            More latent channels means more numbers per frame, so more bits
            but a better rebuild. That is the quality versus size trade-off.
          </p>
        </section>
      </div>

      <EvaluationSection ev={data.evaluation} models={data.models} />

      <section className="panel wide">
        <div className="panel-title"><h2>Real compress → decode test</h2>
          <span>first 8 s of one Hindi test file</span></div>
        <table className="table">
          <thead>
            <tr><th>Budget</th><th>Real bitrate</th><th>Model used</th><th>Mel MSE</th><th>Error</th></tr>
          </thead>
          <tbody>
            {MEASURED.map((r, i) => (
              <tr key={r.budget}>
                <td>{r.budget} kbps</td>
                <td>{r.real.toFixed(2)} kbps</td>
                <td>{r.model}</td>
                <td>{r.mse.toFixed(4)}</td>
                <td>
                  <div className="bar-track small">
                    <div className="bar-fill" style={{
                      width: `${(r.mse / 0.0062) * 100}%`, background: COLORS[i] }} />
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="muted">
          Honest limits: this is one clip, and MSE of the spectrogram is not
          the same as how good the voice sounds. Listening tests would be the
          next step.
        </p>
      </section>
    </main>
  );
}

// ------------------------------------------
// Tab 3: Data analytics
// ------------------------------------------

function Analytics({ data, failed }) {
  if (failed) return <p className="error">Could not load analytics. Is the backend running?</p>;
  if (!data) return <p className="muted">Loading…</p>;

  const d = data.dataset;
  const splits = ["train", "validation", "test"];
  const langs = ["hindi", "english"];

  const total = (key) =>
    splits.reduce((s, sp) => s + langs.reduce((t, l) => t + d[sp][l][key], 0), 0);

  const totalFiles = total("files");
  const totalHours = total("hours");

  const languageTotals = langs.map((l) => ({
    label: l[0].toUpperCase() + l.slice(1),
    files: splits.reduce((s, sp) => s + d[sp][l].files, 0),
    hours: splits.reduce((s, sp) => s + d[sp][l].hours, 0)
  }));

  const splitRows = splits.map((sp, i) => ({
    label: sp,
    value: langs.reduce((s, l) => s + d[sp][l].files, 0),
    color: COLORS[i]
  }));

  const hindi = languageTotals[0].files;
  const hindiShare = totalFiles ? (hindi / totalFiles) * 100 : 0;

  return (
    <main className="fade">
      <div className="intro">
        <p className="eyebrow">DATA ANALYTICS</p>
        <h1>What was it <span>trained on?</span></h1>
        <p>
          Counted live from the <code>dataset</code> folder. Audio is split
          into train (the model learns from it), validation (to watch for
          over-fitting) and test (only for the final score).
        </p>
      </div>

      <div className="cards">
        <div className="card"><span>Audio files</span><strong>{totalFiles}</strong></div>
        <div className="card"><span>Total speech</span><strong>{totalHours.toFixed(1)} h</strong></div>
        <div className="card"><span>Hindi share</span><strong>{hindiShare.toFixed(0)}%</strong></div>
        <div className="card"><span>Sample rate</span><strong>16 kHz</strong></div>
      </div>

      <div className="grid">
        <section className="panel">
          <div className="panel-title"><h2>Files per split</h2>
            <span>{splits.length} splits</span></div>
          <Bars rows={splitRows} digits={0} />

          <h3>Language balance</h3>
          <div className="stack">
            {languageTotals.map((l, i) => (
              <div key={l.label}
                   style={{ width: `${(l.files / Math.max(totalFiles, 1)) * 100}%`,
                            background: COLORS[i] }}
                   title={`${l.label}: ${l.files} files`}>
                {l.label}
              </div>
            ))}
          </div>
          <p className="muted">
            {languageTotals.map((l) => `${l.label}: ${l.files} files (${l.hours.toFixed(1)} h)`).join("  ·  ")}
          </p>
        </section>

        <section className="panel">
          <div className="panel-title"><h2>Split details</h2></div>
          <table className="table">
            <thead>
              <tr><th>Split</th><th>Language</th><th>Files</th><th>Hours</th><th>MB</th></tr>
            </thead>
            <tbody>
              {splits.flatMap((sp) =>
                langs.map((l) => (
                  <tr key={sp + l}>
                    <td>{sp}</td><td>{l}</td>
                    <td>{d[sp][l].files}</td>
                    <td>{d[sp][l].hours}</td>
                    <td>{d[sp][l].megabytes}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </section>
      </div>

      <section className="panel wide">
        <div className="panel-title"><h2>How one audio file is processed</h2></div>
        <div className="pipeline">
          {[
            ["Audio", "16 kHz mono"],
            ["Log-mel", "80 bands"],
            ["1 s window", "63 frames"],
            ["Encoder", "2 conv layers"],
            ["Quantise", "3 or 4 bits"],
            [".vai file", "bit-packed"],
            ["Decoder", "rebuild mel"],
            ["HiFi-GAN", "back to sound"]
          ].map(([a, b], i) => (
            <div key={a} className="step">
              <strong>{a}</strong><span>{b}</span>
            </div>
          ))}
        </div>
      </section>
    </main>
  );
}

// ------------------------------------------
// Top level: header with tabs
// ------------------------------------------

const TABS = [
  ["lab", "Codec Lab"],
  ["performance", "Model Performance"],
  ["analytics", "Data Analytics"]
];

function App() {
  const [tab, setTab] = useState("lab");
  const [data, setData] = useState(null);
  const [failed, setFailed] = useState(false);

  // Load the numbers for the two dashboard tabs once.
  useEffect(() => {
    fetch("/api/analytics")
      .then((r) => {
        if (!r.ok) throw new Error("failed");
        return r.json();
      })
      .then(setData)
      .catch(() => setFailed(true));
  }, []);

  return (
    <div className="shell">
      <header>
        <a className="brand" href="/">◖ Vaani<span>AI</span></a>

        <nav className="tabs">
          {TABS.map(([id, label]) => (
            <button key={id} type="button"
                    className={tab === id ? "tab active" : "tab"}
                    onClick={() => setTab(id)}>
              {label}
            </button>
          ))}
        </nav>
      </header>

      {/* The lab stays mounted so a result is not lost when you switch tabs */}
      <div style={{ display: tab === "lab" ? "block" : "none" }}>
        <CodecLab />
      </div>
      {tab === "performance" && <Performance data={data} failed={failed} />}
      {tab === "analytics" && <Analytics data={data} failed={failed} />}

      <footer>
        <span>Vaani AI · Neural Speech Compression</span>
        <span>Local Processing · 16 kHz Mono</span>
      </footer>
    </div>
  );
}

createRoot(
  document.getElementById("root")
).render(<App />);
