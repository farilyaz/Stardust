// Shows the repository's GitHub stars in the header. The count is kept for an
// hour, and simply left out when GitHub can't be reached.
const KEY = 'stardust.stars', HOUR = 36e5;
const show = n => {
  const el = document.getElementById('stars');
  el.querySelector('b').textContent = n < 1000 ? n : (n / 1000).toFixed(1).replace('.0', '') + 'k';
  el.title = `${n} stars on GitHub`;
  el.hidden = false;
};
let saved = null;
try { saved = JSON.parse(localStorage.getItem(KEY)); } catch { /* storage is optional */ }
if (saved) show(saved.n);
if (!saved || Date.now() - saved.at > HOUR) {
  try {
    const res = await fetch('https://api.github.com/repos/farilyaz/Stardust');
    const n = res.ok ? (await res.json()).stargazers_count : null;
    if (Number.isInteger(n)) {
      show(n);
      try { localStorage.setItem(KEY, JSON.stringify({ n, at: Date.now() })); } catch { /* storage is optional */ }
    }
  } catch { /* offline or blocked */ }
}
