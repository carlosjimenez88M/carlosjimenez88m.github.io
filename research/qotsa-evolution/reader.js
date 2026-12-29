/* Progressive figure enlargement. Sources remain ordinary, downloadable SVGs. */

(() => {
  const viewer = document.querySelector('#figure-viewer');
  if (!viewer) return;
  const image = viewer.querySelector('img');
  const stage = viewer.querySelector('.figure-stage');
  const indicator = viewer.querySelector('.zoom-indicator');
  const detailWidth = 1160;
  let initialWidth = detailWidth;
  let width = initialWidth;
  const resize = value => {
    width = Math.max(Math.min(240, stage.clientWidth), Math.min(2900, value));
    image.style.width = width + 'px';
    indicator.textContent = Math.round(width / initialWidth * 100) + '%';
  };
  document.querySelectorAll('a.figure-zoom,button.figure-open').forEach(control => {
    control.addEventListener('click', event => {
      const original = control.closest('figure').querySelector('img');
      const source = original.currentSrc || original.src;
      if (typeof viewer.showModal !== 'function') {
        event.preventDefault();
        location.href = source;
        return;
      }
      event.preventDefault();
      image.src = source;
      image.alt = original.alt;
      viewer.showModal();
      initialWidth = Math.min(detailWidth, stage.clientWidth) || detailWidth;
      resize(initialWidth);
      stage.scrollLeft = 0;
      stage.scrollTop = 0;
    });
  });
  viewer.querySelector('[data-action="close"]').addEventListener('click', () => viewer.close());
  viewer.querySelector('[data-action="less"]').addEventListener('click', () => resize(width - initialWidth / 4));
  viewer.querySelector('[data-action="more"]').addEventListener('click', () => resize(width + initialWidth / 4));
  viewer.querySelector('[data-action="fit"]').addEventListener('click', () => resize(stage.clientWidth));
  viewer.querySelector('[data-action="detail"]').addEventListener('click', () => resize(detailWidth));
})();
