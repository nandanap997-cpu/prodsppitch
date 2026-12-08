const menuToggle = document.querySelector("#menuToggle");
const siteNav = document.querySelector("#siteNav");
const envelope = document.querySelector("#envelope");
const envelopeButton = document.querySelector("#envelopeButton");
const closeLetter = document.querySelector("#closeLetter");
const musicToggle = document.querySelector("#musicToggle");
const musicLabel = document.querySelector("#musicLabel");
const toast = document.querySelector("#toast");

let toastTimeout;
let audioContext;
let masterGain;
let musicEnabled = false;
let audioGeneration = 0;

function showToast(message) {
  toast.textContent = message;
  toast.classList.add("is-visible");
  window.clearTimeout(toastTimeout);
  toastTimeout = window.setTimeout(() => toast.classList.remove("is-visible"), 3200);
}

function setEnvelopeOpen(isOpen) {
  // Keep the paper's close action and the envelope's accessible state in sync.
  envelope.classList.toggle("is-open", isOpen);
  envelopeButton.setAttribute("aria-expanded", String(isOpen));
  envelopeButton.setAttribute("aria-label", isOpen ? "Letter opened" : "Open your letter");
  closeLetter.hidden = !isOpen;
}

envelopeButton.addEventListener("click", () => {
  setEnvelopeOpen(envelopeButton.getAttribute("aria-expanded") !== "true");
});

closeLetter.addEventListener("click", () => setEnvelopeOpen(false));

document.querySelectorAll(".secret-card, .reason-item").forEach((card) => {
  card.addEventListener("click", () => {
    const isExpanded = card.getAttribute("aria-expanded") === "true";
    card.setAttribute("aria-expanded", String(!isExpanded));
  });
});

menuToggle.addEventListener("click", () => {
  const isOpen = menuToggle.getAttribute("aria-expanded") === "true";
  menuToggle.setAttribute("aria-expanded", String(!isOpen));
  menuToggle.querySelector(".sr-only").textContent = isOpen ? "Open navigation" : "Close navigation";
  siteNav.classList.toggle("is-open", !isOpen);
});

siteNav.querySelectorAll("a").forEach((link) => {
  link.addEventListener("click", () => {
    menuToggle.setAttribute("aria-expanded", "false");
    menuToggle.querySelector(".sr-only").textContent = "Open navigation";
    siteNav.classList.remove("is-open");
  });
});

function createSoundscape() {
  // Create a quiet ambient pad only after the visitor opts in; never autoplay.
  const AudioContextConstructor = window.AudioContext || window.webkitAudioContext;
  if (!AudioContextConstructor) return false;

  audioContext = new AudioContextConstructor();
  masterGain = audioContext.createGain();
  masterGain.gain.value = 0;

  const filter = audioContext.createBiquadFilter();
  filter.type = "lowpass";
  filter.frequency.value = 760;
  filter.connect(masterGain);
  masterGain.connect(audioContext.destination);

  [130.81, 196, 261.63, 329.63].forEach((frequency, index) => {
    const oscillator = audioContext.createOscillator();
    const voiceGain = audioContext.createGain();
    oscillator.type = "sine";
    oscillator.frequency.value = frequency;
    oscillator.detune.value = index % 2 === 0 ? -4 : 4;
    voiceGain.gain.value = index === 0 ? 0.19 : 0.105;
    oscillator.connect(voiceGain);
    voiceGain.connect(filter);
    oscillator.start();
  });
  return true;
}

musicToggle.addEventListener("click", () => {
  const shouldEnable = musicToggle.getAttribute("aria-pressed") !== "true";
  if (!shouldEnable) {
    musicEnabled = false;
    musicToggle.setAttribute("aria-pressed", "false");
    musicLabel.textContent = "A little music";
    const generation = ++audioGeneration;
    if (audioContext && masterGain) {
      masterGain.gain.setTargetAtTime(0, audioContext.currentTime, 0.25);
      window.setTimeout(() => {
        if (generation === audioGeneration && !musicEnabled) audioContext.suspend();
      }, 1000);
    }
    return;
  }

  if (!audioContext && !createSoundscape()) {
    showToast("This browser doesn't support the optional ambient music.");
    return;
  }

  musicToggle.disabled = true;
  audioContext.resume().then(() => {
    musicEnabled = true;
    audioGeneration += 1;
    masterGain.gain.setTargetAtTime(0.13, audioContext.currentTime, 1.1);
    musicToggle.setAttribute("aria-pressed", "true");
    musicLabel.textContent = "Music is playing";
    musicToggle.disabled = false;
  }).catch((error) => {
    musicToggle.disabled = false;
    musicToggle.setAttribute("aria-pressed", "false");
    musicLabel.textContent = "A little music";
    console.error("Could not start the optional ambient music.", error);
    showToast("The ambient music couldn't start. You can still enjoy the surprise without it.");
  });
});

function addStars(container, count) {
  if (!container) return;
  // Generate decorative stars instead of repeating them in the page markup.
  for (let index = 0; index < count; index += 1) {
    const star = document.createElement("span");
    star.className = "star";
    star.style.left = `${Math.random() * 100}%`;
    star.style.top = `${Math.random() * 100}%`;
    star.style.animationDelay = `${Math.random() * -4}s`;
    star.style.animationDuration = `${3 + Math.random() * 4}s`;
    if (index % 5 === 0) {
      star.style.width = "3px";
      star.style.height = "3px";
    }
    container.append(star);
  }
}

addStars(document.querySelector("#stars"), 58);
addStars(document.querySelector(".finale__stars"), 46);

