// ============================================================
// AI DEBATE CHAMBER - PRODUCTION FRONTEND
// Connects to Flask + Ollama + Scikit-Learn ML Judge
// ============================================================

let currentTopic = "";
let lastSpeaker = null;
let lastMessage = "";
let currentRound = 1;
let debateRunning = false;

const MAX_ROUNDS = 5;
const TURN_DELAY_MS = 1500;

let advocateArguments = [];
let challengerArguments = [];

// ------------------------------------------------------------
// DOM ELEMENTS
// ------------------------------------------------------------

const topicInput = document.getElementById("topicInput");
const startBtn = document.getElementById("startBtn");
const nextBtn = document.getElementById("nextTurnBtn");

const feedA = document.getElementById("feedA");
const feedB = document.getElementById("feedB");

const displayTopic = document.getElementById("displayTopic");
const networkStatus = document.getElementById("networkStatus");
const statusText = document.getElementById("statusText");

const dotA = document.getElementById("dotA");
const dotB = document.getElementById("dotB");
const globalDot = document.getElementById("globalDot");

const judgeOverlay = document.getElementById("judgeOverlay");

const DEBATE_API = "http://127.0.0.1:5000/api/debate";
const ML_API = "http://127.0.0.1:5000/api/machine-learning";

// ------------------------------------------------------------
// HELPER FUNCTIONS
// ------------------------------------------------------------

function sleep(milliseconds) {
    return new Promise((resolve) => {
        setTimeout(resolve, milliseconds);
    });
}

function toggleTyping(agent, show) {
    const existingIndicator = document.getElementById("typingIndicator");

    if (existingIndicator) {
        existingIndicator.remove();
    }

    if (!show) {
        return;
    }

    const feed = agent === "A" ? feedA : feedB;

    const wrapper = document.createElement("div");
    wrapper.className = "typing-wrapper";
    wrapper.id = "typingIndicator";

    wrapper.innerHTML = `
        <div class="typing-indicator">
            <div class="typing-dot"></div>
            <div class="typing-dot"></div>
            <div class="typing-dot"></div>
        </div>
    `;

    feed.appendChild(wrapper);
    feed.scrollTop = feed.scrollHeight;
}

function setActiveAgent(agent) {
    dotA.classList.remove("active");
    dotB.classList.remove("active");

    if (agent === "A") {
        dotA.classList.add("active");
        statusText.textContent =
            `Agent A is generating Round ${currentRound}...`;
    } else {
        dotB.classList.add("active");
        statusText.textContent =
            `Agent B is generating Round ${currentRound}...`;
    }
}

function clearActiveAgents() {
    dotA.classList.remove("active");
    dotB.classList.remove("active");
}

function appendMessage(agent, text, round) {
    toggleTyping(agent, false);

    const messageBox = document.createElement("div");

    messageBox.classList.add(
        "msg",
        agent === "A" ? "msg-adv" : "msg-chal"
    );

    const roundTag = document.createElement("div");
    roundTag.className = "round-tag";
    roundTag.textContent =
        `Round ${round} · ${
            agent === "A" ? "Advocate" : "Challenger"
        }`;

    const messageText = document.createElement("div");
    messageText.className = "msg-text";
    messageText.textContent = text;

    messageBox.appendChild(roundTag);
    messageBox.appendChild(messageText);

    const feed = agent === "A" ? feedA : feedB;

    feed.appendChild(messageBox);
    feed.scrollTop = feed.scrollHeight;
}

function setProcessingState(isProcessing) {
    startBtn.disabled = isProcessing || debateRunning;
    nextBtn.disabled = true;

    if (isProcessing) {
        topicInput.disabled = true;

        networkStatus.textContent = "COMPUTING";
        networkStatus.style.color = "#eab308";
        networkStatus.style.borderColor =
            "rgba(234, 179, 8, 0.3)";
    } else {
        networkStatus.textContent = "IDLE";
        networkStatus.style.color = "#8b5cf6";
        networkStatus.style.borderColor =
            "rgba(139, 92, 246, 0.3)";
    }
}

async function readJsonResponse(response) {
    const data = await response.json();

    if (!response.ok) {
        throw new Error(
            data.error ||
            `Server request failed with status ${response.status}.`
        );
    }

    return data;
}

function resetDebateState() {
    currentRound = 1;
    lastSpeaker = null;
    lastMessage = "";
    debateRunning = true;

    advocateArguments = [];
    challengerArguments = [];

    feedA.innerHTML = "";
    feedB.innerHTML = "";

    if (judgeOverlay) {
        judgeOverlay.style.display = "none";
    }
}

// ------------------------------------------------------------
// BACKEND REQUESTS
// ------------------------------------------------------------

async function startDebateRequest() {
    const response = await fetch(`${DEBATE_API}/start`, {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify({
            topic: currentTopic
        })
    });

    return readJsonResponse(response);
}

async function nextTurnRequest() {
    const response = await fetch(`${DEBATE_API}/next-turn`, {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify({
            topic: currentTopic,
            last_speaker: lastSpeaker,
            last_message: lastMessage
        })
    });

    return readJsonResponse(response);
}

async function trainJudge() {
    statusText.textContent =
        "Training the RandomForest regression judge...";

    const response = await fetch(`${ML_API}/train`, {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        }
    });

    return readJsonResponse(response);
}

async function evaluateDebate() {
    statusText.textContent =
        "ML Judge is calculating the final verdict...";

    const advocateText = advocateArguments.join("\n\n");
    const challengerText = challengerArguments.join("\n\n");

    const response = await fetch(`${ML_API}/evaluate`, {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify({
            advocate_text: advocateText,
            challenger_text: challengerText
        })
    });

    return readJsonResponse(response);
}

// ------------------------------------------------------------
// AUTOMATIC DEBATE LOOP
// ------------------------------------------------------------

async function generateNextTurn() {
    const expectedAgent = lastSpeaker === "A" ? "B" : "A";

    setActiveAgent(expectedAgent);
    toggleTyping(expectedAgent, true);
    setProcessingState(true);

    const data = await nextTurnRequest();

    if (!data.agent || !data.message) {
        throw new Error(
            "The backend did not return an agent and message."
        );
    }

    lastSpeaker = data.agent;
    lastMessage = data.message;

    appendMessage(
        lastSpeaker,
        lastMessage,
        currentRound
    );

    if (lastSpeaker === "A") {
        advocateArguments.push(lastMessage);
    } else {
        challengerArguments.push(lastMessage);
    }

    clearActiveAgents();
    setProcessingState(false);
}

async function runAutomaticDebate() {
    while (debateRunning && currentRound <= MAX_ROUNDS) {
        // Agent B responds to Agent A.
        await sleep(TURN_DELAY_MS);
        await generateNextTurn();

        // A completed round consists of one A and one B response.
        if (lastSpeaker === "B") {
            if (currentRound >= MAX_ROUNDS) {
                break;
            }

            currentRound += 1;
        }

        // Agent A responds for the next round.
        await sleep(TURN_DELAY_MS);
        await generateNextTurn();
    }

    await finishDebate();
}

// ------------------------------------------------------------
// ML JUDGE DISPLAY
// ------------------------------------------------------------

function showJudgeVerdict(verdict, metrics) {
    if (!judgeOverlay) {
        alert(
            `${verdict.winner} won.\n` +
            `Agent A: ${verdict.advocate_score}/10\n` +
            `Agent B: ${verdict.challenger_score}/10`
        );

        return;
    }

    const scoreA = Number(verdict.advocate_score);
    const scoreB = Number(verdict.challenger_score);

    const mse = metrics?.mse ?? "N/A";
    const r2 = metrics?.r2_score ?? "N/A";

    const judgeCard = judgeOverlay.querySelector(".judge-card");

    if (!judgeCard) {
        return;
    }

    judgeCard.innerHTML = "";

    const header = document.createElement("div");
    header.className = "judge-header";
    header.innerHTML = `
        <div class="judge-icon">⚖️</div>
        <h2>Machine Learning Judge Verdict</h2>
        <p>
            Scikit-Learn RandomForestRegressor
            · Mathematical feature analysis complete
        </p>
    `;

    const scores = document.createElement("div");
    scores.className = "judge-scores";

    scores.innerHTML = `
        <div class="score-card advocate-score-card">
            <p>Agent A · Advocate</p>
            <div class="score-num">
                ${scoreA.toFixed(2)} / 10
            </div>
            <div class="score-bar">
                <div
                    class="score-fill advocate-fill"
                    style="width: ${Math.min(scoreA * 10, 100)}%">
                </div>
            </div>
        </div>

        <div class="vs-badge">VS</div>

        <div class="score-card challenger-score-card">
            <p>Agent B · Challenger</p>
            <div class="score-num">
                ${scoreB.toFixed(2)} / 10
            </div>
            <div class="score-bar">
                <div
                    class="score-fill challenger-fill"
                    style="width: ${Math.min(scoreB * 10, 100)}%">
                </div>
            </div>
        </div>
    `;

    const verdictBox = document.createElement("div");
    verdictBox.className = "verdict-box";

    verdictBox.innerHTML = `
        <strong>Winner: ${verdict.winner}</strong>
        <br><br>
        The regression model analyzed the complete arguments from
        ${MAX_ROUNDS} rounds using numerical language features such
        as word count, vocabulary richness, complexity and sentiment.
    `;

    const metricsBox = document.createElement("div");
    metricsBox.className = "judge-metrics";

    metricsBox.innerHTML = `
        <div class="metric">
            <div class="label">Model Used</div>
            <div class="val">RandomForestRegressor</div>
        </div>

        <div class="metric">
            <div class="label">Arguments Analyzed</div>
            <div class="val">
                ${advocateArguments.length + challengerArguments.length}
            </div>
        </div>

        <div class="metric">
            <div class="label">Mean Squared Error</div>
            <div class="val">${mse}</div>
        </div>

        <div class="metric">
            <div class="label">R² Score</div>
            <div class="val">${r2}</div>
        </div>
    `;

    const resetButton = document.createElement("button");
    resetButton.className = "btn-reset";
    resetButton.textContent = "Reset Debate";

    resetButton.addEventListener("click", () => {
        window.location.reload();
    });

    judgeCard.appendChild(header);
    judgeCard.appendChild(scores);
    judgeCard.appendChild(verdictBox);
    judgeCard.appendChild(metricsBox);
    judgeCard.appendChild(resetButton);

    judgeOverlay.style.display = "flex";
}

async function finishDebate() {
    debateRunning = false;

    clearActiveAgents();
    toggleTyping("A", false);
    globalDot.classList.remove("live");

    networkStatus.textContent = "JUDGING";
    networkStatus.style.color = "#22c55e";

    try {
        const trainingResult = await trainJudge();
        const verdict = await evaluateDebate();

        statusText.textContent =
            `Debate completed. Winner: ${verdict.winner}.`;

        networkStatus.textContent = "COMPLETE";

        showJudgeVerdict(
            verdict,
            trainingResult.metrics
        );
    } catch (error) {
        console.error("ML Judge failed:", error);

        statusText.textContent =
            "Debate completed, but ML evaluation failed.";

        networkStatus.textContent = "ERROR";

        alert(`ML Judge error: ${error.message}`);
    }
}

// ------------------------------------------------------------
// START BUTTON
// ------------------------------------------------------------

startBtn.addEventListener("click", async () => {
    const topic = topicInput.value.trim();

    if (!topic) {
        alert("Please enter a debate topic first.");
        return;
    }

    currentTopic = topic;
    displayTopic.textContent = `"${currentTopic}"`;

    resetDebateState();

    globalDot.classList.add("live");
    topicInput.disabled = true;
    startBtn.disabled = true;
    nextBtn.disabled = true;

    setActiveAgent("A");
    toggleTyping("A", true);
    setProcessingState(true);

    try {
        const data = await startDebateRequest();

        if (!data.message) {
            throw new Error(
                "The backend did not return Agent A's opening argument."
            );
        }

        lastSpeaker = data.agent || "A";
        lastMessage = data.message;

        advocateArguments.push(lastMessage);

        appendMessage(
            "A",
            lastMessage,
            currentRound
        );

        clearActiveAgents();
        setProcessingState(false);

        statusText.textContent =
            "Debate running automatically...";

        await runAutomaticDebate();
    } catch (error) {
        console.error("Debate failed:", error);

        debateRunning = false;

        toggleTyping("A", false);
        toggleTyping("B", false);
        clearActiveAgents();

        globalDot.classList.remove("live");

        networkStatus.textContent = "ERROR";
        statusText.textContent = "Debate failed.";

        alert(`Debate error: ${error.message}`);

        startBtn.disabled = false;
        topicInput.disabled = false;
    }
});

// The debate now runs automatically.
// Keep the original button disabled so accidental clicks cannot
// create overlapping Ollama requests.
nextBtn.disabled = true;
nextBtn.style.display = "none";