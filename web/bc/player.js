const canvas = document.querySelector('canvas')
const status = document.querySelector('#status')
const engine = 'https://emularity-engine.ux-b.archive.org/'
const bios = 'https://emularity-bios.ux-b.archive.org/'
const disks = 'https://cors.archive.org/cors/'

function boot() {
  const P = window.PCELoader
  const mount = (name, url) => P.mountFile('/' + name, P.fetchFile(name, url))
  const config = P(
    P.model('macplus'), P.nativeResolution(512, 342), P.scale(1),
    P.emulatorJS(engine + 'pce-macplus.js.gz'),
    P.locateAdditionalEmulatorJS(file => engine + file),
    P.fileSystemKey('BattleChessMacintosh'),
    ...['pce-macplus.rom', 'pce-macplus-pcex.rom', 'pce-macplus-pram.dat'].map(file => mount(file, bios + file)),
    mount('pce-macplus.cfg', 'https://emularity-config.ux-b.archive.org/pce-macplus.cfg'),
    mount('fd1.img', disks + 'mac_MacOS_6.0.8/MacOS_6.0.8_System_Startup.img'),
    mount('fd2.img', disks + 'BattleChessMacintosh/BattleChess.img'),
  )
  new window.Emulator(canvas, () => {
    clearTimeout(downloadTimeout)
    document.querySelector('#error').hidden = true
    progress.value = 2
    launch().catch(console.error).finally(() => {
      // If Finder changes, leave the real Mac accessible for manual launch.
      status.hidden = true
      canvas.focus({ preventScroll: true })
    })
  }, config)
    .setSplashImage(status.querySelector('img').src)
    .start({ hasCustomCSS: true })
}

const progress = document.querySelector('progress')
function failed() {
  clearTimeout(downloadTimeout)
  status.hidden = true
  document.querySelector('#error').hidden = false
}
const downloadTimeout = setTimeout(failed, 60000)
window.addEventListener('DOMContentLoaded', () => {
  if (!window.PCELoader || !window.BrowserFS) return failed()
  progress.value = 1
  try { boot() } catch (error) {
    console.error(error)
    failed()
  }
})

// Unlock the Mac's sound after a real interaction on autoplay-restricted browsers.
function unlockAudio() {
  const audio = window.SDL?.audioContext
  if (audio?.state === 'suspended') audio.resume().catch(() => {})
}
window.addEventListener('pointerdown', unlockAudio)
window.addEventListener('keydown', unlockAudio)

const wait = ms => new Promise(resolve => setTimeout(resolve, ms))

async function click(x, y, count = 2) {
  function send(type, buttons = 0) {
    const rect = canvas.getBoundingClientRect()
    canvas.dispatchEvent(new MouseEvent(type, {
      clientX: rect.left + x * rect.width / 512,
      clientY: rect.top + y * rect.height / 342,
      buttons, bubbles: true, cancelable: true, view: window,
    }))
  }
  send('mousemove')
  await wait(180)
  for (let i = 0; i < count; i++) {
    send('mousedown', 1)
    await wait(75)
    send('mouseup')
    await wait(75)
  }
}

// Finder and the game draw directly to a monochrome framebuffer. Sample small
// regions only during startup so slower machines never have to race a timer.
function whiteFraction(x, y, width, height) {
  const pixels = canvas.getContext('2d').getImageData(x, y, width, height).data
  let white = 0
  for (let i = 0; i < pixels.length; i += 4) if (pixels[i] > 128) white++
  return white / (width * height)
}

async function launch() {
  const loop = window.Browser?.mainLoop
  const timing = window._emscripten_set_main_loop_timing
  const boost = typeof timing === 'function' && loop?.timingMode === 1
  const originalInterval = loop?.timingValue
  if (boost) timing(0, 3)
  try {
    for (let poll = 0; poll < 160; poll++) {
      await wait(200)
      const menu = whiteFraction(215, 2, 110, 15)
      if (menu > .76 && menu < .88) {
        // The game has replaced Finder's menu bar. Dismiss the title once drawn.
        const title = whiteFraction(10, 24, 490, 90)
        if (title > .14 && title < .30) {
          progress.value = 5
          await click(255, 195, 1)
          await wait(600)
          return
        }
      } else if (menu > .98) {
        const files = whiteFraction(28, 70, 230, 75)
        const disk = whiteFraction(443, 124, 55, 12)
        if (files > .8 && files < .96) {
          progress.value = 4
          await click(23, 105)
          await wait(900)
        } else if (progress.value < 4 && (disk > .72 || disk < .28)) {
          progress.value = 3
          await click(471, 104)
          await wait(540)
        }
      }
    }
  } finally {
    if (boost) timing(1, originalInterval)
  }
}
