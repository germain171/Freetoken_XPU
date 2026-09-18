// Shared across benchmark.html and search.html -- both pages include the same
// hardware-card and running-banner markup (same element ids) so these functions
// work unmodified on either page. chat.html has its own self-contained script;
// its layout is different enough that sharing isn't worth the coupling.
"use strict";

var API = ""; // same origin as this page (served by web/launcher.py)

function sleep(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }

function fmtGB(n) { return n.toFixed(1) + " GB"; }

function fitLabel(fit) {
  if (fit === "comfortable") return "Comfortable fit";
  if (fit === "tight") return "Tight fit";
  if (fit === "unknown") return "Fit unverified";
  return "Too large";
}

function hostResourceBits(hw) {
  var bits = [];
  if (hw.cpu_logical_cores) bits.push(hw.cpu_logical_cores + " CPU threads");
  if (hw.host_ram_total_gb != null) {
    bits.push(fmtGB(hw.host_ram_free_gb != null ? hw.host_ram_free_gb : hw.host_ram_total_gb) +
      (hw.host_ram_free_gb != null ? " free / " + fmtGB(hw.host_ram_total_gb) + " RAM" : " RAM"));
  }
  if (hw.disk_read_mb_s != null) bits.push(Math.round(hw.disk_read_mb_s) + " MB/s disk");
  return bits;
}

async function copyToClipboard(text, btnEl) {
  // The command is always visible in the box next to this button, so on
  // clipboard failure (blocked permission, insecure context, etc.) just
  // point at it instead of a prompt() dialog -- fewer surprising popups,
  // and it degrades to something that's already true rather than a retry.
  var original = btnEl.textContent;
  try {
    await navigator.clipboard.writeText(text);
    btnEl.textContent = "Copied!";
  } catch (err) {
    btnEl.textContent = "Select the command above to copy";
  }
  setTimeout(function () { btnEl.textContent = original; }, 1800);
}

async function loadHardware() {
  var hwName = document.getElementById("hwName");
  var hwSub = document.getElementById("hwSub");
  var vramText = document.getElementById("vramText");
  var vramFill = document.getElementById("vramFill");
  if (!hwName) return null;
  try {
    var res = await fetch(API + "/api/hardware");
    var hw = await res.json();
    if (!hw.available) {
      hwName.textContent = "No Intel XPU or CUDA device detected";
      hwSub.textContent = [hw.reason || ""].concat(hostResourceBits(hw)).filter(Boolean).join(" · ");
      return hw;
    }
    hwName.textContent = hw.name + (hw.backend ? " (" + hw.backend.toUpperCase() + ")" : "");
    var bits = [];
    if (hw.subslices) bits.push(hw.subslices + " subslices");
    if (hw.driver_version) bits.push("driver " + hw.driver_version);
    bits = bits.concat(hostResourceBits(hw));
    hwSub.textContent = bits.join(" · ");
    if (vramText && vramFill) {
      var used = hw.total_vram_gb - hw.free_vram_gb;
      vramText.textContent = fmtGB(used) + " / " + fmtGB(hw.total_vram_gb);
      vramFill.style.width = Math.min(100, (used / hw.total_vram_gb) * 100) + "%";
    }
    return hw;
  } catch (err) {
    hwName.textContent = "Could not reach the launcher backend";
    hwSub.textContent = String(err);
    return { available: false };
  }
}

async function checkRunning() {
  var banner = document.getElementById("runningBanner");
  if (!banner) return;
  var runningModelId = document.getElementById("runningModelId");
  var runningDot = document.getElementById("runningDot");
  var runningTitle = document.getElementById("runningTitle");
  var runningSub = document.getElementById("runningSub");
  try {
    var ls = await fetch(API + "/api/launch/status").then(function (r) { return r.json(); });
    if (ls.status === "ready" && ls.model_id) {
      runningModelId.textContent = ls.model_id;
      runningDot.className = "dot ok";
      runningTitle.firstChild.textContent = "Currently running: ";
      runningSub.textContent = "A model is already loaded and serving.";
      banner.classList.add("visible");
    } else if ((ls.status === "loading" || ls.status === "launching") && ls.model_id) {
      runningModelId.textContent = ls.model_id;
      runningDot.className = "dot warn";
      runningTitle.firstChild.textContent = "Starting: ";
      runningSub.textContent = "Model is loading, not ready to chat yet.";
      banner.classList.add("visible");
    } else if (ls.status === "error" && ls.model_id) {
      runningModelId.textContent = ls.model_id;
      runningDot.className = "dot bad";
      runningTitle.firstChild.textContent = "Failed to start: ";
      runningSub.textContent = "ft serve hit an error loading this model.";
      banner.classList.add("visible");
    } else {
      banner.classList.remove("visible");
    }
  } catch (err) {
    banner.classList.remove("visible");
  }
}

function wireRunningBanner() {
  var openChatBtn = document.getElementById("openChatBtn");
  var unloadBtn = document.getElementById("unloadBtn");
  if (!openChatBtn) return;
  openChatBtn.addEventListener("click", function () { window.location.href = "chat.html"; });
  unloadBtn.addEventListener("click", async function () {
    unloadBtn.disabled = true;
    unloadBtn.textContent = "Unloading…";
    try {
      await fetch(API + "/api/unload", { method: "POST" });
    } catch (err) { /* best-effort -- the banner recheck below reflects the true state either way */ }
    unloadBtn.disabled = false;
    unloadBtn.textContent = "Unload model";
    await checkRunning();
    await loadHardware(); // VRAM is free again now, worth refreshing
  });
}
