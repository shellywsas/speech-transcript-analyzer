(() => {
  const form = document.getElementById("analyzer-form");
  const audioInput = document.getElementById("audio-file");
  const audioPreview = document.getElementById("audio-preview");
  const videoPreview = document.getElementById("video-preview");
  const transcriptFileInput = document.getElementById("transcript-file");
  const transcriptTextInput = document.getElementById("transcript-text");
  const statusEl = document.getElementById("status-msg");
  const resultsEl = document.getElementById("results");
  const reportMetaEl = document.getElementById("report-meta");
  const summaryGridEl = document.getElementById("summary-grid");
  const reportBodyEl = document.getElementById("report-body");
  const pdfBtn = document.getElementById("pdf-btn");
  const copyBtn = document.getElementById("copy-btn");
  const demoBtn = document.getElementById("demo-btn");

  let demoAudioBuffer = null;
  let lastPlainTextReport = "";

  function setStatus(message, isError = false) {
    if (!message) {
      statusEl.hidden = true;
      statusEl.textContent = "";
      statusEl.classList.remove("is-error");
      return;
    }
    statusEl.hidden = false;
    statusEl.textContent = message;
    statusEl.classList.toggle("is-error", isError);
  }

  function formatTimestamp(seconds) {
    const total = Math.max(0, Math.round(seconds));
    const mins = String(Math.floor(total / 60)).padStart(2, "0");
    const secs = String(total % 60).padStart(2, "0");
    return `${mins}:${secs}`;
  }

  function median(values) {
    if (!values.length) return 0;
    const sorted = [...values].sort((a, b) => a - b);
    const mid = Math.floor(sorted.length / 2);
    return sorted.length % 2 === 0
      ? (sorted[mid - 1] + sorted[mid]) / 2
      : sorted[mid];
  }

  function splitTranscriptIntoBlocks(text) {
    const trimmed = text.trim();
    if (!trimmed) return [];

    // If the user separated paragraphs with blank lines, respect those paragraphs.
    const paragraphs = trimmed
      .split(/\r?\n\s*\r?\n/)
      .map((p) => p.replace(/\s+/g, " ").trim())
      .filter(Boolean);
    if (paragraphs.length > 1) return paragraphs;

    // Otherwise split into sentences and group every 2-3 sentences into a natural block.
    const rawLines = trimmed
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter(Boolean);
    const sentences =
      rawLines.length > 1
        ? rawLines
        : trimmed
            .split(/(?<=[.!?])\s+/)
            .map((s) => s.trim())
            .filter(Boolean);

    if (sentences.length <= 2) return sentences;

    const blocks = [];
    const groupSize = sentences.length >= 6 ? 3 : 2;
    for (let i = 0; i < sentences.length; i += groupSize) {
      blocks.push(sentences.slice(i, i + groupSize).join(" "));
    }
    return blocks;
  }

  function estimatePitchHz(frame, sampleRate) {
    const minLag = Math.floor(sampleRate / 380);
    const maxLag = Math.floor(sampleRate / 75);
    if (frame.length <= maxLag) return null;

    let energy = 0;
    for (let i = 0; i < frame.length; i++) {
      energy += frame[i] * frame[i];
    }
    if (energy < 1e-5) return null;

    let bestLag = -1;
    let bestCorr = 0;
    for (let lag = minLag; lag <= maxLag; lag++) {
      let corr = 0;
      let normA = 0;
      let normB = 0;
      for (let i = 0; i < frame.length - lag; i++) {
        corr += frame[i] * frame[i + lag];
        normA += frame[i] * frame[i];
        normB += frame[i + lag] * frame[i + lag];
      }
      const denom = Math.sqrt(normA * normB);
      const normalized = denom > 0 ? corr / denom : 0;
      if (normalized > bestCorr) {
        bestCorr = normalized;
        bestLag = lag;
      }
    }
    return bestCorr >= 0.45 && bestLag > 0 ? sampleRate / bestLag : null;
  }

  function analyzeAudioBuffer(audioBuffer) {
    const sampleRate = audioBuffer.sampleRate;
    const raw = audioBuffer.getChannelData(0);
    const totalDuration = audioBuffer.duration;

    const frameSize = Math.floor(sampleRate * 0.03);
    const hopSize = Math.floor(sampleRate * 0.015);
    const rmsFrames = [];

    for (let start = 0; start + frameSize <= raw.length; start += hopSize) {
      let sumSq = 0;
      for (let i = 0; i < frameSize; i++) {
        const s = raw[start + i];
        sumSq += s * s;
      }
      rmsFrames.push({
        time: start / sampleRate,
        sampleStart: start,
        rms: Math.sqrt(sumSq / frameSize),
      });
    }

    if (!rmsFrames.length) {
      return { totalDuration, segments: [] };
    }

    const nonZeroRms = rmsFrames.map((f) => f.rms).filter((r) => r > 1e-5);
    const medRms = median(nonZeroRms);
    const threshold = Math.max(0.008, medRms * 0.35);

    const rawIntervals = [];
    let inSpeech = false;
    let segStart = 0;

    for (const frame of rmsFrames) {
      if (frame.rms >= threshold && !inSpeech) {
        inSpeech = true;
        segStart = frame.time;
      } else if (frame.rms < threshold && inSpeech) {
        inSpeech = false;
        rawIntervals.push([segStart, frame.time]);
      }
    }
    if (inSpeech) {
      rawIntervals.push([segStart, totalDuration]);
    }

    // Merge natural short pauses (< 1.1s) so we analyze full thoughts/turns instead of every 2 seconds.
    const merged = [];
    for (const interval of rawIntervals) {
      if (!merged.length) {
        merged.push([...interval]);
      } else {
        const prev = merged[merged.length - 1];
        if (interval[0] - prev[1] < 1.1) {
          prev[1] = interval[1];
        } else {
          merged.push([...interval]);
        }
      }
    }
    const cleanIntervals = merged.filter(([s, e]) => e - s >= 0.4);

    const segments = [];
    let prevEnd = 0;

    cleanIntervals.forEach(([startSec, endSec], idx) => {
      const durationSec = Math.max(0.01, endSec - startSec);
      const pauseBeforeSec = Math.max(0, startSec - prevEnd);
      prevEnd = endSec;

      const segFrames = rmsFrames.filter(
        (f) => f.time >= startSec && f.time <= endSec
      );
      const segRms = median(segFrames.map((f) => f.rms));

      // Pitch contour across the segment
      const pitches = [];
      const step = Math.max(1, Math.floor(segFrames.length / 18));
      for (let i = 0; i < segFrames.length; i += step) {
        const sIdx = segFrames[i].sampleStart;
        const slice = raw.subarray(sIdx, Math.min(raw.length, sIdx + frameSize * 2));
        const hz = estimatePitchHz(slice, sampleRate);
        if (hz) pitches.push(hz);
      }

      let medianPitchHz = null;
      let pitchTrend = "יציב";
      if (pitches.length >= 4) {
        medianPitchHz = median(pitches);
        const half = Math.floor(pitches.length / 2);
        const firstHalf = median(pitches.slice(0, half));
        const secondHalf = median(pitches.slice(half));
        const ratio = (secondHalf - firstHalf) / Math.max(firstHalf, 1);
        if (ratio > 0.08) pitchTrend = "עולה בסוף";
        else if (ratio < -0.08) pitchTrend = "יורד בסוף";
      }

      // Estimate syllable rate from local RMS peaks
      let peaks = 0;
      const peakFloor = Math.max(threshold, segRms * 0.65);
      let lastPeakTime = -1;
      for (let i = 1; i < segFrames.length - 1; i++) {
        const curr = segFrames[i];
        if (
          curr.rms >= peakFloor &&
          curr.rms > segFrames[i - 1].rms &&
          curr.rms >= segFrames[i + 1].rms &&
          curr.time - lastPeakTime >= 0.12
        ) {
          peaks++;
          lastPeakTime = curr.time;
        }
      }
      const syllablesPerSec = peaks / durationSec;

      segments.push({
        index: idx + 1,
        startSec,
        endSec,
        durationSec,
        pauseBeforeSec,
        medianPitchHz,
        pitchTrend,
        rmsEnergy: segRms,
        syllablesPerSec,
      });
    });

    return { totalDuration, segments };
  }

  function describeSegment(seg, globalPitch, globalRms, globalRate) {
    const isLoud = seg.rmsEnergy > globalRms * 1.3;
    const isQuiet = seg.rmsEnergy < globalRms * 0.7;

    let pitchLevel = "normal";
    if (seg.medianPitchHz && globalPitch) {
      const diff = (seg.medianPitchHz - globalPitch) / globalPitch;
      if (diff > 0.1) pitchLevel = "high";
      else if (diff < -0.1) pitchLevel = "low";
    }

    const isFast = seg.syllablesPerSec > Math.max(4.6, globalRate * 1.2);
    const isSlow = seg.syllablesPerSec < Math.min(2.4, globalRate * 0.8);

    // 1. Human-friendly tone & volume description
    let toneText = "טון רגיל ונעים";
    if (isLoud && pitchLevel === "high" && isFast) {
      toneText = "קול חזק ונרגש (או נסער)";
    } else if (isLoud && pitchLevel === "low") {
      toneText = "קול חזק ותקיף";
    } else if (isLoud) {
      toneText = "קול חזק וברור";
    } else if (isQuiet && pitchLevel === "high") {
      toneText = "קול שקט ועדין";
    } else if (isQuiet) {
      toneText = "קול שקט וחלש";
    } else if (pitchLevel === "high") {
      toneText = "טון גבוה";
    } else if (pitchLevel === "low") {
      toneText = "טון נמוך ורגוע";
    }

    if (seg.pitchTrend === "עולה בסוף") {
      toneText += ", טון עולה בסוף (כמו שאלה)";
    } else if (seg.pitchTrend === "יורד בסוף") {
      toneText += ", טון יורד בסוף";
    }

    // 2. Human-friendly pace description
    let paceText = "קצב רגיל";
    if (seg.syllablesPerSec > Math.max(5.5, globalRate * 1.4)) {
      paceText = "דיבור מהיר מאוד";
    } else if (isFast) {
      paceText = "דיבור מהיר";
    } else if (isSlow) {
      paceText = seg.pauseBeforeSec >= 1.0 ? "דיבור איטי ומהוסס" : "דיבור איטי";
    }

    // 3. Human-friendly continuity & pauses description
    const continuityParts = [];
    if (seg.pauseBeforeSec >= 1.8) {
      continuityParts.push("עצירה מורגשת לפני הקטע");
    } else if (seg.pauseBeforeSec >= 1.1) {
      continuityParts.push("הפסקה קצרה לפני הקטע");
    } else {
      continuityParts.push("דיבור רציף");
    }

    if (seg.durationSec >= 10) {
      continuityParts.push("קטע דיבור ארוך");
    }

    return `${toneText} • ${paceText} • ${continuityParts.join(", ")}`;
  }

  function mapTranscriptToSegments(lines, segments) {
    if (!segments.length) return [];
    if (!lines.length) {
      return segments.map((seg) => ({ seg, text: `(קטע דיבור ${seg.index})` }));
    }
    if (lines.length <= segments.length) {
      return segments.map((seg, i) => {
        const lineIdx = Math.min(
          lines.length - 1,
          Math.floor((i * lines.length) / segments.length)
        );
        return { seg, text: lines[lineIdx] };
      });
    }
    return lines.map((line, i) => {
      const segIdx = Math.min(
        segments.length - 1,
        Math.floor((i * segments.length) / lines.length)
      );
      return { seg: segments[segIdx], text: line };
    });
  }

  function renderReport(analysis, transcriptText, mode, sourceName) {
    const { totalDuration, segments } = analysis;
    if (!segments.length) {
      setStatus("לא זוהה דיבור ברור בקובץ האודיו.", true);
      resultsEl.hidden = true;
      return;
    }

    const pitches = segments.map((s) => s.medianPitchHz).filter(Boolean);
    const globalPitch = pitches.length ? median(pitches) : null;
    const globalRms = median(segments.map((s) => s.rmsEnergy));
    const globalRate = median(segments.map((s) => s.syllablesPerSec));

    const totalSpeech = segments.reduce((acc, s) => acc + s.durationSec, 0);
    const speechPct = totalDuration > 0 ? Math.round((totalSpeech / totalDuration) * 100) : 0;

    const today = new Date().toLocaleDateString("he-IL");
    reportMetaEl.textContent = `קובץ: ${sourceName} | תאריך הפקה: ${today}`;

    let overallPace = "קצב רגיל";
    if (globalRate > 4.6) overallPace = "דיבור מהיר";
    else if (globalRate < 2.5) overallPace = "דיבור איטי";

    summaryGridEl.innerHTML = "";
    const stats = [
      ["אורך ההקלטה", `${Math.round(totalDuration)} שניות`],
      ["זמן דיבור", `${Math.round(totalSpeech)} שניות (${speechPct}%)`],
      ["קטעי דיבור", `${segments.length}`],
      ["קצב דיבור כללי", overallPace],
    ];
    for (const [label, value] of stats) {
      const box = document.createElement("div");
      box.className = "stat-box";
      const lbl = document.createElement("span");
      lbl.className = "stat-label";
      lbl.textContent = label;
      const val = document.createElement("span");
      val.className = "stat-value";
      val.textContent = value;
      box.append(lbl, val);
      summaryGridEl.appendChild(box);
    }

    const lines = splitTranscriptIntoBlocks(transcriptText);
    const paired = mapTranscriptToSegments(lines, segments).map((item, idx) => ({
      index: idx + 1,
      note: describeSegment(item.seg, globalPitch, globalRms, globalRate),
      text: item.text,
    }));

    reportBodyEl.innerHTML = "";
    const plainLines = [
      `דוח ניתוח דיבור (${sourceName} - ${today})`,
      `אורך הקלטה: ${Math.round(totalDuration)} שניות | זמן דיבור: ${Math.round(totalSpeech)} שניות (${speechPct}%) | קצב כללי: ${overallPace}`,
      "",
    ];

    if (mode === "inline" || mode === "both") {
      const h3 = document.createElement("h3");
      h3.className = "report-section-title";
      h3.textContent = "המלל עם ההערות";
      reportBodyEl.appendChild(h3);
      plainLines.push("=== המלל עם ההערות ===");

      for (const item of paired) {
        const card = document.createElement("div");
        card.className = "segment-item";
        const textEl = document.createElement("p");
        textEl.className = "segment-text";
        textEl.textContent = item.text;
        const noteEl = document.createElement("div");
        noteEl.className = "segment-note";
        noteEl.textContent = `איך זה נשמע: ${item.note}`;
        card.append(textEl, noteEl);
        reportBodyEl.appendChild(card);
        plainLines.push(`${item.text}\n[איך זה נשמע: ${item.note}]\n`);
      }
    }

    if (mode === "notes" || mode === "both") {
      const h3 = document.createElement("h3");
      h3.className = "report-section-title";
      h3.textContent = "הערות למלל";
      reportBodyEl.appendChild(h3);
      plainLines.push("=== הערות למלל ===");

      for (const item of paired) {
        const card = document.createElement("div");
        card.className = "segment-item";
        const textEl = document.createElement("p");
        textEl.className = "segment-text";
        textEl.textContent = `${item.index}. לגבי המשפטים: "${item.text}"`;
        const noteEl = document.createElement("div");
        noteEl.className = "segment-note";
        noteEl.textContent = `איך זה נשמע: ${item.note}`;
        card.append(textEl, noteEl);
        reportBodyEl.appendChild(card);
        plainLines.push(`${item.index}. לגבי המשפטים: "${item.text}"\n   -> איך זה נשמע: ${item.note}\n`);
      }
    }

    lastPlainTextReport = plainLines.join("\n");
    resultsEl.hidden = false;
    setStatus("הניתוח הושלם! אפשר ללחוץ על 'שמירה כ-PDF' כדי להפיק קובץ PDF.");
  }

  function clearPreviews() {
    audioPreview.hidden = true;
    audioPreview.removeAttribute("src");
    videoPreview.hidden = true;
    videoPreview.removeAttribute("src");
  }

  audioInput.addEventListener("change", () => {
    demoAudioBuffer = null;
    clearPreviews();
    const file = audioInput.files?.[0];
    if (!file) return;

    if (file.type.startsWith("image/")) {
      setStatus("נבחר קובץ תמונה — נא לבחור קובץ הקלטה או סרטון שיש בו סאונד.", true);
      audioInput.value = "";
      return;
    }

    setStatus("");
    const url = URL.createObjectURL(file);
    const isVideo =
      file.type.startsWith("video/") ||
      /\.(mp4|mov|webm|mkv|avi|m4v)$/i.test(file.name);
    if (isVideo) {
      videoPreview.src = url;
      videoPreview.hidden = false;
    } else {
      audioPreview.src = url;
      audioPreview.hidden = false;
    }
  });

  transcriptFileInput.addEventListener("change", async () => {
    const file = transcriptFileInput.files?.[0];
    if (!file) return;
    transcriptTextInput.value = await file.text();
  });

  demoBtn.addEventListener("click", async () => {
    setStatus("מכין דוגמה...");
    const sr = 16000;
    const ctx = new OfflineAudioContext(1, sr * 7, sr);
    const buffer = ctx.createBuffer(1, sr * 7, sr);
    const data = buffer.getChannelData(0);

    // Synthesize 2 speech-like modulated bursts separated by a 1.3s pause.
    const bursts = [
      { start: 0.2, end: 2.6, baseHz: 175, modHz: 4.2, amp: 0.35 },
      { start: 3.9, end: 6.5, baseHz: 155, modHz: 2.4, amp: 0.28 },
    ];
    for (const b of bursts) {
      const s0 = Math.floor(b.start * sr);
      const s1 = Math.floor(b.end * sr);
      for (let i = s0; i < s1; i++) {
        const t = (i - s0) / sr;
        const env = 0.5 + 0.5 * Math.sin(2 * Math.PI * b.modHz * t);
        const hz = b.baseHz + (b === bursts[1] ? t * 18 : 0);
        data[i] = b.amp * env * Math.sin(2 * Math.PI * hz * t);
      }
    }

    demoAudioBuffer = buffer;
    transcriptTextInput.value =
      "היוש, יש לי שאלה קטנה לגבי הפרויקט.\nאני לא לגמרי בטוחה אם זה הכיוון הנכון...";
    clearPreviews();
    const mode = form.querySelector('input[name="mode"]:checked')?.value || "inline";
    const analysis = analyzeAudioBuffer(demoAudioBuffer);
    renderReport(analysis, transcriptTextInput.value, mode, "הקלטה לדוגמה");
  });

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const file = audioInput.files?.[0];
    if (!file && !demoAudioBuffer) {
      setStatus("נא לבחור קובץ הקלטה קודם (או ללחוץ על 'טען דוגמה לבדיקה').", true);
      audioInput.focus();
      return;
    }

    try {
      setStatus("מנתח את ההקלטה...");
      const mode = form.querySelector('input[name="mode"]:checked')?.value || "inline";
      let buffer = demoAudioBuffer;
      let sourceName = "הקלטה לדוגמה";
      if (file) {
        if (file.type.startsWith("image/")) {
          setStatus("קובץ תמונה אינו מכיל סאונד. נא לבחור קובץ אודיו או וידאו.", true);
          return;
        }
        const arrayBuf = await file.arrayBuffer();
        const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        try {
          buffer = await audioCtx.decodeAudioData(arrayBuf);
        } finally {
          await audioCtx.close();
        }
        sourceName = file.name;
      }
      const analysis = analyzeAudioBuffer(buffer);
      renderReport(analysis, transcriptTextInput.value, mode, sourceName);
    } catch (err) {
      setStatus(
        `לא הצלחנו לחלץ סאונד מהקובץ (${err.message}). אם זה סרטון בפורמט מיוחד, נסו להמיר ל-MP4 או MP3.`,
        true
      );
    }
  });

  pdfBtn.addEventListener("click", () => {
    window.print();
  });

  copyBtn.addEventListener("click", async () => {
    if (!lastPlainTextReport) return;
    await navigator.clipboard.writeText(lastPlainTextReport);
    setStatus("הדוח הועתק ללוח!");
  });
})();
