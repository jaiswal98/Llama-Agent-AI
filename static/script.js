const chatButton = document.getElementById("chat-button");
const chatContainer = document.getElementById("chat-container");
const sendBtn = document.getElementById("send-btn");
const userInput = document.getElementById("user-input");
const chatBox = document.getElementById("chat-box");

chatButton.addEventListener("click", () => {
  chatContainer.classList.toggle("hidden");
});

sendBtn.addEventListener("click", sendMessage);
userInput.addEventListener("keypress", (e) => {
  if (e.key === "Enter") sendMessage();
});

async function sendMessage() {
  const message = userInput.value.trim();
  if (!message) return;

  appendMessage("user", message);
  userInput.value = "";

  try {
    const response = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        messages: [{ role: "user", content: message }]
      })
    });

    if (!response.ok) {
      appendMessage("error", await readError(response));
      return;
    }

    const data = await response.json();
    const botReply = data.choices[0].message.content.trim();
    if (botReply) {
      appendMessage("bot", botReply);
    } else {
      appendMessage("error", "The AI model sent an empty reply. Please try again.");
    }
  } catch (err) {
    console.error(err);
    appendMessage("error", "Can't reach the chat server. Check that it is running, then try again.");
  }
}

// The server sends { detail: "readable message" } for errors it recognises.
async function readError(response) {
  const data = await response.json().catch(() => null);
  if (data && typeof data.detail === "string") return data.detail;
  return "Something went wrong on the server. Please try again.";
}

// Replies are untrusted: only these tags and attributes reach the page.
// Images are left out because loading one can send chat text to another site.
const SANITIZE_OPTIONS = {
  ALLOWED_TAGS: [
    "p", "br", "hr", "strong", "em", "del", "code", "pre", "blockquote",
    "ul", "ol", "li", "h1", "h2", "h3", "h4", "h5", "h6", "a",
    "table", "thead", "tbody", "tr", "th", "td"
  ],
  ALLOWED_ATTR: ["href", "title", "start", "align"],
  ALLOW_DATA_ATTR: false,
  ALLOW_ARIA_ATTR: false,
  RETURN_DOM_FRAGMENT: true
};

function renderMarkdown(text) {
  const html = marked.parse(text, { gfm: true, breaks: true });
  const fragment = DOMPurify.sanitize(html, SANITIZE_OPTIONS);
  fragment.querySelectorAll("a").forEach((link) => {
    link.target = "_blank";
    link.rel = "noopener noreferrer";
  });
  return fragment;
}

function appendMessage(role, text) {
  const msgDiv = document.createElement("div");
  msgDiv.classList.add("message", role);
  if (role === "bot") {
    msgDiv.appendChild(renderMarkdown(text));
  } else {
    msgDiv.textContent = text;
  }
  chatBox.appendChild(msgDiv);
  chatBox.scrollTop = chatBox.scrollHeight;
}
