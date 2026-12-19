const roles = {
  Agent: ["Agentas", "Kas atlieka veiksmą?", "#4256d0"],
  Cause: ["Priežastis", "Kodėl tai vyksta?", "#da7132"],
  Event: ["Įvykis", "Kas vyksta arba keičiasi?", "#128869"],
  Patient: ["Paveikiamasis", "Į ką nukreiptas veiksmas?", "#9c55c5"],
  Manner: ["Atlikimo būdas", "Kaip atliekamas veiksmas?", "#c0487d"],
  Means: ["Priemonė", "Kuo ar kokiu metodu atliekamas veiksmas?", "#187fa8"],
  Place: ["Vieta", "Kur tai vyksta?", "#b28a14"],
  Time: ["Laikas", "Kada tai vyksta?", "#d04948"],
  Depictive: ["Dalyvio apibūdinimas", "Kokia dalyvio būsena veiksmo metu?", "#637c24"],
  Result: ["Rezultatas", "Koks veiksmo rezultatas?", "#6851a3"],
};
const find = selector => document.querySelector(selector);
function element(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}
find("#help").onclick = () => find("dialog").showModal();
for (const button of document.querySelectorAll(".dismiss")) {
  button.onclick = () => button.closest("dialog").close();
}
for (const [label, hint] of Object.values(roles)) {
  find("dl").append(element("dt", label), element("dd", hint));
}
function roleButton(role, label, action) {
  const button = element("button", label);
  if (role) {
    button.style.setProperty("--color", roles[role][2]);
    button.title = roles[role][1];
  }
  button.onclick = () => action(button);
  find(".roles").append(button);
  return button;
}

function inputPage(form) {
  const text = form.elements.text;
  const file = form.elements.file;
  const alert = find("[role=alert]");
  const tabs = document.querySelectorAll(".tabs button");
  const submit = find(".primary");
  function mode(upload) {
    text.disabled = find("#editor").hidden = upload;
    file.disabled = find("#uploader").hidden = !upload;
    tabs[0].setAttribute("aria-pressed", !upload);
    tabs[1].setAttribute("aria-pressed", upload);
  }
  tabs.forEach((tab, i) => tab.onclick = () => {
    mode(i === 1);
    alert.hidden = true;
  });
  mode(form.dataset.file === "yes");
  function update() {
    const n = (text.value.match(/\S+/gu) || []).length;
    find("#count").textContent = n.toLocaleString("lt");
    find("#sample").hidden = !!text.value;
    find("#clear").hidden = !text.value;
    text.setCustomValidity(n > 4000 ? "Galima pateikti iki 4 000 žodžių." :
      text.value && !n ? "Įveskite tekstą." : "");
  }
  update();
  text.oninput = () => { alert.hidden = true; update(); };
  find("#clear").onclick = () => { text.value = ""; text.oninput(); text.focus(); };
  find("#sample").onclick = () => {
    text.value = "Šeštadienį Kaune vyko miesto šventė. Į ją susirinko keli tūkstančiai žmonių.";
    text.oninput();
    text.focus();
  };
  file.onchange = () => {
    alert.hidden = true;
    find("#uploader strong").textContent = file.files[0]?.name || "Pasirinkite failą";
  };
  // Multipart string fields convert LF to CRLF, shifting every subsequent offset.
  form.onformdata = ({formData}) => {
    if (!text.disabled && text.value.includes("\n")) {
      formData.delete("text");
      formData.set("file", new Blob([text.value], {type:"text/plain"}), "tekstas.txt");
    }
  };
  form.onsubmit = () => {
    submit.disabled = true;
    find(".primary span").textContent = "Anotuojama…";
  };
  window.addEventListener("pageshow", () => {
    submit.disabled = false;
    find(".primary span").textContent = "Anotuoti";
    update();
  });
  for (const [role, [label, hint]] of Object.entries(roles)) {
    roleButton(role, label, button => {
      const open = button.getAttribute("aria-pressed") !== "true";
      for (const item of find(".roles").children) item.setAttribute("aria-pressed", false);
      button.setAttribute("aria-pressed", open);
      find("#description").textContent = open ? hint : "";
    });
  }
}

function resultPage(data) {
  const chars = Array.from(data.Text); // Python code points, including CR and LF
  const spans = data.Annotations;
  const article = find("article");
  function details(at) {
    const list = find("#details div");
    list.replaceChildren();
    for (const {Start, End, Element} of spans) {
      if (Start <= at && at < End) {
        const heading = element("strong", roles[Element][0] + "  [" + Start + ", " + End + ")");
        heading.style.color = roles[Element][2];
        list.append(heading, element("p", chars.slice(Start, End).join("")));
      }
    }
    find("#details").showModal();
  }
  function show(role, button) {
    for (const item of find(".roles").children) item.setAttribute("aria-pressed", item === button);
    // Split only at boundaries. Count active spans so nested roles survive.
    const events = new Map([[0, []], [chars.length, []]]);
    for (const {Start, End, Element} of spans) {
      if (role && Element !== role) continue;
      for (const [at, delta] of [[Start, 1], [End, -1]]) {
        if (!events.has(at)) events.set(at, []);
        events.get(at).push([Element, delta]);
      }
    }
    const active = new Map();
    const fragment = document.createDocumentFragment();
    let from = 0;
    for (const to of [...events.keys()].sort((a,b) => a-b)) {
      const part = chars.slice(from, to).join("");
      if (!active.size) fragment.append(part);
      else {
        const at = from;
        const mark = element("mark", part);
        mark.setAttribute("role", "button");
        mark.tabIndex = 0;
        mark.onkeydown = event => {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            details(at);
          }
        };
        const keys = [...active.keys()];
        mark.title = keys.map(k => roles[k][0]).join(", ");
        mark.setAttribute("aria-label", part + " – " + mark.title);
        const colors = keys.map((k,i) => roles[k][2] + "38 " +
          (100*i/keys.length) + "% " + (100*(i+1)/keys.length) + "%");
        mark.style.background = keys.length === 1 ? roles[keys[0]][2]+"38" :
          "linear-gradient(" + colors.join(",") + ")";
        mark.onclick = () => details(at);
        fragment.append(mark);
      }
      for (const [key, delta] of events.get(to)) {
        const count = (active.get(key) || 0) + delta;
        if (count) active.set(key, count);
        else active.delete(key);
      }
      from = to;
    }
    article.replaceChildren(fragment);
  }
  const all = roleButton(null, "Visos (" + spans.length + ")", button => show(null, button));
  for (const [role, [label]] of Object.entries(roles)) {
    const count = spans.filter(s => s.Element === role).length;
    if (count) roleButton(role, label + " (" + count + ")", button => show(role, button));
  }
  show(null, all);
  find("#download").onclick = () => {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], {type:"application/json"}));
    link.download = "tekstas.predictions.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 10000);
  };
}
if (find("form")) inputPage(find("form"));
else resultPage(JSON.parse(find("#data").textContent));
