const videoElement = document.querySelector("#videoElement");
const canvasElement = document.querySelector("#outputCanvas");
const canvasCtx = canvasElement.getContext("2d");

// Load sounds
const clapSound = new Audio("sounds/clap.wav");
const kickSound = new Audio("sounds/kick.wav");

// Flags to avoid repeated sound spam
let clapPlayed = false;
let thumbsPlayed = false;

// Setup camera
navigator.mediaDevices.getUserMedia({ video: true })
  .then(stream => {
    videoElement.srcObject = stream;
  })
  .catch(err => console.error("Camera access error:", err));

// Mediapipe Hands setup
const hands = new Hands({
  locateFile: (file) => {
    return `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`;
  }
});

hands.setOptions({
  maxNumHands: 2,
  modelComplexity: 1,
  minDetectionConfidence: 0.7,
  minTrackingConfidence: 0.5
});

hands.onResults(onResults);

function onResults(results) {
  canvasCtx.save();
  canvasCtx.clearRect(0, 0, canvasElement.width, canvasElement.height);
  canvasCtx.drawImage(results.image, 0, 0, canvasElement.width, canvasElement.height);

  if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
    for (let landmarks of results.multiHandLandmarks) {
      drawConnectors(canvasCtx, landmarks, HAND_CONNECTIONS, { color: '#00FF00', lineWidth: 2 });
      drawLandmarks(canvasCtx, landmarks, { color: '#FF0000', lineWidth: 1 });
    }

    detectGestures(results.multiHandLandmarks);
  }

  canvasCtx.restore();
}

// Gesture detection logic
function detectGestures(landmarksArray) {
  if (landmarksArray.length === 2) {
    // Possible clap gesture: check distance between palms
    const hand1Palm = landmarksArray[0][0]; // Wrist
    const hand2Palm = landmarksArray[1][0]; // Wrist

    const distance = Math.sqrt(
      Math.pow(hand1Palm.x - hand2Palm.x, 2) +
      Math.pow(hand1Palm.y - hand2Palm.y, 2)
    );

    if (distance < 0.1 && !clapPlayed) {
      clapSound.play();
      clapPlayed = true;
      setTimeout(() => clapPlayed = false, 1000);
    }
  }

  if (landmarksArray.length === 1) {
    const landmarks = landmarksArray[0];

    // Thumb tip & index tip for thumbs up detection
    const thumbTip = landmarks[4];
    const indexTip = landmarks[8];

    // Condition: thumb is higher (y smaller) than index finger
    if (thumbTip.y < indexTip.y - 0.05 && !thumbsPlayed) {
      kickSound.play();
      thumbsPlayed = true;
      setTimeout(() => thumbsPlayed = false, 1000);
    }
  }
}

// Connect camera to Mediapipe
const camera = new Camera(videoElement, {
  onFrame: async () => {
    await hands.send({ image: videoElement });
  },
  width: 640,
  height: 480
});
camera.start();
