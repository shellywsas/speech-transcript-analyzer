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
    const minLag = Math.floor(sampleRate / 500);
    const maxLag = Math.floor(sampleRate / 70);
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

  function countWords(text) {
    const cleaned = text.trim();
    if (!cleaned) return 0;
    return cleaned.split(/\s+/).filter(Boolean).length;
  }

  function measureWindow(raw, sampleRate, rmsFrames, threshold, startSec, endSec, prevEndSec, blockText = "") {
    const segFrames = rmsFrames.filter(
      (f) => f.time >= startSec && f.time <= endSec
    );
    const activeFrames = segFrames.filter((f) => f.rms >= threshold);
    const usedFrames = activeFrames.length >= 3 ? activeFrames : segFrames;
    const segRms = median(usedFrames.map((f) => f.rms));

    const frameSize = Math.floor(sampleRate * 0.03);
    const pitches = [];
    const step = Math.max(1, Math.floor(usedFrames.length / 24));
    for (let i = 0; i < usedFrames.length; i += step) {
      const sIdx = usedFrames[i].sampleStart;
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

    // Sharper syllable-peak detection on active speech frames (10ms hop, 80ms min gap)
    let peaks = 0;
    const peakFloor = Math.max(threshold, segRms * 0.45);
    let lastPeakTime = -1;
    for (let i = 1; i < segFrames.length - 1; i++) {
      const curr = segFrames[i];
      if (
        curr.rms >= peakFloor &&
        curr.rms > segFrames[i - 1].rms &&
        curr.rms >= segFrames[i + 1].rms &&
        curr.time - lastPeakTime >= 0.08
      ) {
        peaks++;
        lastPeakTime = curr.time;
      }
    }

    const hopSec = 0.01;
    const activeDuration = Math.max(0.35, activeFrames.length * hopSec);
    const audioSyllablesPerSec = peaks / activeDuration;

    // If transcript text is available, words/sec is a far more reliable pace signal
    const wordCount = countWords(blockText);
    const wordsPerSec = wordCount > 0 ? wordCount / activeDuration : null;
    const syllablesPerSec =
      wordsPerSec !== null ? Math.max(audioSyllablesPerSec, wordsPerSec * 2.1) : audioSyllablesPerSec;

    // Detect if there was a noticeable silent pause at the start of this block
    let pauseBeforeSec = Math.max(0, startSec - prevEndSec);
    if (segFrames.length) {
      const firstActiveIdx = segFrames.findIndex((f) => f.rms >= threshold);
      if (firstActiveIdx > 0) {
        pauseBeforeSec = Math.max(
          pauseBeforeSec,
          segFrames[firstActiveIdx].time - startSec
        );
      }
    }

    return {
      startSec,
      endSec,
      durationSec: Math.max(0.1, endSec - startSec),
      pauseBeforeSec,
      medianPitchHz,
      pitchTrend,
      rmsEnergy: segRms,
      syllablesPerSec,
      wordsPerSec,
    };
  }

  function analyzeAudioBuffer(audioBuffer, transcriptBlocks = []) {
    const sampleRate = audioBuffer.sampleRate;
    const raw = audioBuffer.getChannelData(0);
    const totalDuration = audioBuffer.duration;

    const frameSize = Math.floor(sampleRate * 0.02);
    const hopSize = Math.floor(sampleRate * 0.01);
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
      return { totalDuration, totalSpeech: 0, segments: [] };
    }

    const nonZeroRms = rmsFrames.map((f) => f.rms).filter((r) => r > 1e-5);
    const medRms = median(nonZeroRms);
    const threshold = Math.max(0.008, medRms * 0.3);

    const activeFramesCount = rmsFrames.filter((f) => f.rms >= threshold).length;
    const totalSpeech = Math.min(totalDuration, activeFramesCount * 0.01);

    // Find overall speech span [speechStart, speechEnd]
    const firstActive = rmsFrames.find((f) => f.rms >= threshold);
    const lastActive = [...rmsFrames].reverse().find((f) => f.rms >= threshold);
    if (!firstActive || !lastActive) {
      return { totalDuration, totalSpeech: 0, segments: [] };
    }

    // If the user provided transcript blocks, create EXACTLY ONE analysis per block
    // weighted by each block's character length (never duplicating sentences).
    if (transcriptBlocks.length > 0) {
      const weights = transcriptBlocks.map((b) =>
        Math.max(1, b.replace(/\s+/g, "").length)
      );
      const totalWeight = weights.reduce((a, b) => a + b, 0);
      const spanStart = firstActive.time;
      const spanEnd = Math.min(totalDuration, lastActive.time + 0.03);
      const spanDur = Math.max(0.5, spanEnd - spanStart);

      const segments = [];
      let cursor = spanStart;
      let prevEnd = spanStart;
      transcriptBlocks.forEach((blockText, idx) => {
        const blockDur = (weights[idx] / totalWeight) * spanDur;
        const blockEnd = idx === transcriptBlocks.length - 1 ? spanEnd : cursor + blockDur;
        const measured = measureWindow(
          raw,
          sampleRate,
          rmsFrames,
          threshold,
          cursor,
          blockEnd,
          prevEnd,
          blockText
        );
        segments.push({ index: idx + 1, text: blockText, ...measured });
        prevEnd = blockEnd;
        cursor = blockEnd;
      });
      return { totalDuration, totalSpeech, segments };
    }

    // No transcript provided: detect natural speaking turns (merge pauses < 1.3s and short chunks < 3.5s)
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

    const merged = [];
    for (const interval of rawIntervals) {
      if (!merged.length) {
        merged.push([...interval]);
      } else {
        const prev = merged[merged.length - 1];
        if (interval[0] - prev[1] < 1.3 || prev[1] - prev[0] < 3.5) {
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
      const measured = measureWindow(
        raw,
        sampleRate,
        rmsFrames,
        threshold,
        startSec,
        endSec,
        prevEnd
      );
      segments.push({ index: idx + 1, text: `(קטע דיבור ${idx + 1})`, ...measured });
      prevEnd = endSec;
    });

    return { totalDuration, totalSpeech, segments };
  }

  function describeSegment(seg, globalPitch, globalRms, globalRate) {
    const isLoud = seg.rmsEnergy > globalRms * 1.3;
    const isQuiet = seg.rmsEnergy < globalRms * 0.7;

    let pitchLevel = "normal";
    if (seg.medianPitchHz) {
      const relDiff = globalPitch
        ? (seg.medianPitchHz - globalPitch) / globalPitch
        : 0;
      if (seg.medianPitchHz >= 285 || relDiff > 0.14) {
        pitchLevel = "very_high";
      } else if (seg.medianPitchHz >= 235 || relDiff > 0.08) {
        pitchLevel = "high";
      } else if (seg.medianPitchHz <= 115 || relDiff < -0.10) {
        pitchLevel = "low";
      }
    }

    const isVeryFast =
      (seg.wordsPerSec !== null && seg.wordsPerSec >= 3.6) ||
      seg.syllablesPerSec >= 5.2;
    const isFast =
      isVeryFast ||
      (seg.wordsPerSec !== null && seg.wordsPerSec >= 2.75) ||
      seg.syllablesPerSec >= Math.min(4.2, Math.max(3.8, globalRate * 1.15));
    const isSlow =
      (seg.wordsPerSec !== null && seg.wordsPerSec <= 1.5) ||
      seg.syllablesPerSec <= Math.min(2.4, globalRate * 0.8);

    // 1. Human-friendly tone & volume description
    let toneText = "טון רגיל ונעים";
    if (pitchLevel === "very_high" && isLoud) {
      toneText = "קול גבוה מאוד וחזק (נרגש או נסער)";
    } else if (pitchLevel === "very_high") {
      toneText = "טון גבוה מאוד";
    } else if (isLoud && pitchLevel === "high" && isFast) {
      toneText = "קול חזק ונרגש (או נסער)";
    } else if (isLoud && pitchLevel === "low") {
      toneText = "קול חזק ותקיף";
    } else if (isLoud) {
      toneText = "קול חזק וברור";
    } else if (isQuiet && (pitchLevel === "high" || pitchLevel === "very_high")) {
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
    if (isVeryFast) {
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

  function renderReport(analysis, mode, sourceName) {
    const { totalDuration, totalSpeech, segments } = analysis;
    if (!segments.length) {
      setStatus("לא זוהה דיבור ברור בקובץ האודיו.", true);
      resultsEl.hidden = true;
      return;
    }

    const pitches = segments.map((s) => s.medianPitchHz).filter(Boolean);
    const globalPitch = pitches.length ? median(pitches) : null;
    const globalRms = median(segments.map((s) => s.rmsEnergy));
    const globalRate = median(segments.map((s) => s.syllablesPerSec));

    const speechPct = totalDuration > 0 ? Math.round((totalSpeech / totalDuration) * 100) : 0;

    const today = new Date().toLocaleDateString("he-IL");
    reportMetaEl.textContent = `קובץ: ${sourceName} | תאריך הפקה: ${today}`;

    let overallPace = "קצב רגיל";
    if (globalRate >= 5.2) overallPace = "דיבור מהיר מאוד";
    else if (globalRate >= 4.0) overallPace = "דיבור מהיר";
    else if (globalRate <= 2.4) overallPace = "דיבור איטי";

    let overallTone = "רגיל";
    if (globalPitch && globalPitch >= 285) overallTone = "גבוה מאוד";
    else if (globalPitch && globalPitch >= 235) overallTone = "גבוה";
    else if (globalPitch && globalPitch <= 115) overallTone = "נמוך";

    summaryGridEl.innerHTML = "";
    const stats = [
      ["אורך ההקלטה", `${Math.round(totalDuration)} שניות`],
      ["זמן דיבור", `${Math.round(totalSpeech)} שניות (${speechPct}%)`],
      ["טון כללי", overallTone],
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

    const paired = segments.map((seg) => ({
      index: seg.index,
      note: describeSegment(seg, globalPitch, globalRms, globalRate),
      text: seg.text,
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
    const blocks = splitTranscriptIntoBlocks(transcriptTextInput.value);
    const analysis = analyzeAudioBuffer(demoAudioBuffer, blocks);
    renderReport(analysis, mode, "הקלטה לדוגמה");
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
      const blocks = splitTranscriptIntoBlocks(transcriptTextInput.value);
      const analysis = analyzeAudioBuffer(buffer, blocks);
      renderReport(analysis, mode, sourceName);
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
