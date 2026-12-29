// Extras only: the pages show everything without this file.
"use strict";

// Dates are written in UTC; show them in the reader's own time zone.
for (const time of document.querySelectorAll("time")) {
  const options = { day: "numeric", month: "short", year: "numeric" };
  if ("time" in time.dataset) Object.assign(options, { hour: "2-digit", minute: "2-digit" });
  time.textContent = new Date(time.dateTime).toLocaleString(undefined, options);
}

// Filters above the list of games, with only the choices that occur in it.
const form = document.querySelector(".filters");
const games = [...document.querySelectorAll(".game")];
if (form && games.length > 1) {
  const names = { won: "Won", lost: "Lost", draw: "Draw", unknown: "Unknown" };
  const choices = (key) => [...new Set(games.map((game) => game.dataset[key]))].sort();
  const pick = (key, title) => {
    const label = document.createElement("label");
    const select = document.createElement("select");
    select.id = `filter-${key}`;
    select.add(new Option("All", ""));
    for (const value of choices(key)) {
      select.add(new Option(names[value] || value.charAt(0).toUpperCase() + value.slice(1), value));
    }
    label.append(title, select);
    form.append(label);
    return select;
  };
  const kind = pick("kind", "Time control");
  const result = pick("result", "Result");
  const apply = () => {
    let shown = 0;
    for (const game of games) {
      const fits = (!kind.value || game.dataset.kind === kind.value) && (!result.value || game.dataset.result === result.value);
      game.hidden = !fits;
      shown += fits ? 1 : 0;
    }
    document.getElementById("none").hidden = shown > 0;
  };
  form.addEventListener("change", apply);
  form.addEventListener("submit", (event) => event.preventDefault());
  form.hidden = false;
  apply(); // a browser may restore an earlier choice when the reader comes back
}

// The value under the pointer in the winning-chance graph.
const plot = document.querySelector(".plot");
if (plot) {
  const area = plot.querySelector(".area");
  const points = plot.dataset.points.split("|");
  const cursor = document.createElement("div");
  const tip = document.createElement("div");
  cursor.className = "cursor";
  tip.className = "tip";
  const hide = () => {
    cursor.remove();
    tip.remove();
  };
  area.addEventListener("pointermove", (event) => {
    const box = area.getBoundingClientRect();
    const share = Math.min(1, Math.max(0, (event.clientX - box.left) / box.width));
    const index = Math.round(share * (points.length - 1));
    const x = (index / (points.length - 1)) * box.width;
    tip.textContent = points[index];
    area.append(cursor, tip);
    cursor.style.left = `${x}px`;
    tip.style.left = `${Math.min(Math.max(0, x - tip.offsetWidth / 2), box.width - tip.offsetWidth)}px`;
  });
  area.addEventListener("pointerleave", hide);
}
