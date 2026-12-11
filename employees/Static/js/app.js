/* ============================================================
   Enterprise Application Shell JS
   - Theme toggle (persisted in localStorage, applied before paint
     via the inline snippet in base.html to avoid a flash)
   - Sidebar collapse (persisted)
   - Ctrl/Cmd+K command palette
   Nav items are read from window.APP_NAV_ITEMS, set once in
   components/sidebar.html, so this file has zero page-specific
   knowledge and never needs to be edited when pages are added.
   ============================================================ */

function toggleTheme() {
  var current = document.documentElement.getAttribute('data-theme');
  var next = current === 'dark' ? 'light' : 'dark';
  document.documentElement.setAttribute('data-theme', next);
  localStorage.setItem('app-theme', next);
  var btn = document.getElementById('theme-btn');
  if (btn) btn.textContent = next === 'dark' ? '🌙' : '☀️';
}

(function () {
  var btn = document.getElementById('theme-btn');
  if (btn) {
    var saved = localStorage.getItem('app-theme') || 'dark';
    btn.textContent = saved === 'dark' ? '🌙' : '☀️';
  }

  var sidebar = document.getElementById('appSidebar');
  var toggle = document.getElementById('appSidebarToggle');
  if (sidebar && toggle) {
    if (localStorage.getItem('app_sidebar_collapsed') === '1') {
      sidebar.classList.add('collapsed');
      toggle.textContent = '›';
    }
    toggle.addEventListener('click', function () {
      var collapsed = sidebar.classList.toggle('collapsed');
      toggle.textContent = collapsed ? '›' : '‹';
      localStorage.setItem('app_sidebar_collapsed', collapsed ? '1' : '0');
    });
  }

  var overlay = document.getElementById('appCmdkOverlay');
  var input = document.getElementById('appCmdkInput');
  var list = document.getElementById('appCmdkList');
  var searchBtn = document.getElementById('appSidebarSearch');
  if (!overlay || !input || !list) return;

  var items = window.APP_NAV_ITEMS || [];
  var sel = 0;

  function render(filter) {
    var q = (filter || '').toLowerCase();
    var filtered = items.filter(function (i) { return i.label.toLowerCase().indexOf(q) !== -1; });
    list.innerHTML = '';
    if (!filtered.length) {
      list.innerHTML = '<div class="app-cmdk-empty">No matches</div>';
      return;
    }
    filtered.forEach(function (item, idx) {
      var a = document.createElement('a');
      a.className = 'app-cmdk-item' + (idx === sel ? ' sel' : '');
      a.href = item.href;
      a.innerHTML = '<span class="ico">' + item.ico + '</span><span>' + item.label + '</span><span class="grp">' + item.group + '</span>';
      list.appendChild(a);
    });
  }

  function openPalette() {
    sel = 0; input.value = ''; render('');
    overlay.classList.add('open');
    setTimeout(function () { input.focus(); }, 0);
  }
  function closePalette() { overlay.classList.remove('open'); }

  if (searchBtn) searchBtn.addEventListener('click', openPalette);
  overlay.addEventListener('click', function (e) { if (e.target === overlay) closePalette(); });
  input.addEventListener('input', function () { sel = 0; render(input.value); });
  input.addEventListener('keydown', function (e) {
    var visible = list.querySelectorAll('.app-cmdk-item');
    if (e.key === 'ArrowDown') { e.preventDefault(); sel = Math.min(sel + 1, visible.length - 1); render(input.value); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); sel = Math.max(sel - 1, 0); render(input.value); }
    else if (e.key === 'Enter' && visible[sel]) { window.location.href = visible[sel].href; }
  });
  document.addEventListener('keydown', function (e) {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); openPalette(); }
    if (e.key === 'Escape') closePalette();
  });
})();