const MANIFEST_URL = './manifest.json'

const VIDEO_THUMB_PLACEHOLDER =
  "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 160 90'%3E%3Crect width='160' height='90' fill='%230b0b0b'/%3E%3C/svg%3E"

function byId(id) {
  const el = document.getElementById(id)
  if (!el) throw new Error('Missing element: ' + id)
  return el
}

function filenameToTitle(name) {
  const noExt = name.replace(/\.[^/.]+$/, '')
  return noExt.replace(/_/g, ' ').replace(/\s+/g, ' ').trim()
}

function encodePath(p) {
  return encodeURI(p)
}

function createFigureCard({ title, path }) {
  const figure = document.createElement('figure')
  figure.className = 'figure-block'

  const img = document.createElement('img')
  img.alt = title
  img.loading = 'lazy'
  img.src = encodePath(path)
  figure.appendChild(img)

  return figure
}

function createVideoCard({ title, path }) {
  const card = document.createElement('div')
  card.className = 'media-card'

  const frame = document.createElement('button')
  frame.type = 'button'
  frame.className = 'media-frame media-trigger'
  frame.dataset.type = 'video'
  frame.dataset.src = encodePath(path)
  frame.dataset.title = title

  const img = document.createElement('img')
  img.alt = title
  img.loading = 'lazy'
  img.src = VIDEO_THUMB_PLACEHOLDER
  img.dataset.videoSrc = encodePath(path)
  frame.appendChild(img)

  const badge = document.createElement('div')
  badge.className = 'play-badge'
  badge.setAttribute('aria-hidden', 'true')
  frame.appendChild(badge)

  const caption = document.createElement('div')
  caption.className = 'media-caption'
  caption.textContent = title

  card.appendChild(frame)
  card.appendChild(caption)
  return card
}

function captureVideoPoster(videoSrc, imgEl) {
  return new Promise((resolve) => {
    const video = document.createElement('video')
    video.muted = true
    video.playsInline = true
    video.preload = 'auto'
    video.src = videoSrc
    video.style.position = 'fixed'
    video.style.left = '-9999px'
    video.style.top = '0'
    video.style.width = '1px'
    video.style.height = '1px'
    document.body.appendChild(video)

    const cleanup = () => {
      try {
        video.pause()
        video.removeAttribute('src')
        video.load()
      } catch {
      }
      try {
        video.remove()
      } catch {
      }
    }

    const fail = () => {
      cleanup()
      resolve(false)
    }

    video.addEventListener('error', fail, { once: true })

    video.addEventListener(
      'loadeddata',
      () => {
        const seekTo = Math.min(0.1, (video.duration || 1) / 2)
        const onSeeked = () => {
          video.removeEventListener('seeked', onSeeked)
          try {
            const w = video.videoWidth || 160
            const h = video.videoHeight || 90
            const canvas = document.createElement('canvas')
            canvas.width = w
            canvas.height = h
            const ctx = canvas.getContext('2d')
            if (!ctx) {
              fail()
              return
            }
            ctx.drawImage(video, 0, 0, w, h)
            const dataUrl = canvas.toDataURL('image/jpeg', 0.86)
            if (imgEl && typeof dataUrl === 'string' && dataUrl.startsWith('data:image/')) {
              imgEl.src = dataUrl
              cleanup()
              resolve(true)
              return
            }
            fail()
          } catch {
            fail()
          }
        }

        video.addEventListener('seeked', onSeeked)
        try {
          video.currentTime = seekTo
        } catch {
          fail()
        }
      },
      { once: true }
    )

    try {
      video.load()
    } catch {
      fail()
    }
  })
}

function installVideoPosterObserver() {
  if (!('IntersectionObserver' in window)) {
    document.querySelectorAll('img[data-video-src]').forEach((img) => {
      const src = img.dataset.videoSrc
      if (src) captureVideoPoster(src, img)
    })
    return
  }

  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return
        const img = entry.target
        observer.unobserve(img)
        const src = img.dataset.videoSrc
        if (!src) return
        captureVideoPoster(src, img)
      })
    },
    { rootMargin: '240px 0px' }
  )

  document.querySelectorAll('img[data-video-src]').forEach((img) => observer.observe(img))
}

function renderAbstract() {
  const el = byId('abstractText')
  el.innerHTML = `
    <p>
      Scaling video generation from short to long durations has attracted growing attention as a means to democratize high-quality video creation. The
      central challenge lies in long-term consistency, which requires stable rollout over extended horizons and accurate visual memory of previously
      generated elements. However, the scarcity of high-quality long video data remains a fundamental bottleneck, forcing prior methods to rely on
      suboptimal synthetic data that either limits dynamic range and visual memory or suffers from a large simulation-to-reality gap. To address this,
      we explore a new generation paradigm, Temporal Reasoning-based Rendering (TRR), which better exploits existing short video data for consistent
      long video generation. Under TRR, we propose PlasticMem, which plans contents to generate from scripts, then reasons about and independently
      renders every action based on planning to form a consistent long video. Benchmark results show that PlasticMem, trained on short videos,
      achieves stable long-horizon generation and visual memory at minute scale.
    </p>
  `
}

function renderFigureGroup(container, items) {
  container.innerHTML = ''
  items.forEach((it) => {
    if (!it) return
    const title = it.title || filenameToTitle(it.name)
    container.appendChild(createFigureCard({ title, path: it.path }))
  })
}

function renderVideos(container, items) {
  container.innerHTML = ''
  items.forEach((it) => {
    const title = it.title || filenameToTitle(it.name)
    container.appendChild(createVideoCard({ title, path: it.path }))
  })
}

function installHeroFlip() {
  const btn = document.querySelector('.hero-flip')
  if (!btn) return
  btn.addEventListener('click', () => {
    const next = !btn.classList.contains('is-flipped')
    btn.classList.toggle('is-flipped', next)
    btn.setAttribute('aria-pressed', next ? 'true' : 'false')
  })
  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape') return
    if (!btn.classList.contains('is-flipped')) return
    btn.classList.remove('is-flipped')
    btn.setAttribute('aria-pressed', 'false')
  })
}

async function main() {
  renderAbstract()

  const res = await fetch(MANIFEST_URL, { cache: 'no-store' })
  if (!res.ok) throw new Error('Failed to load manifest.json')
  const manifest = await res.json()

  const figAbstract = byId('fig-abstract')
  const figIntroduction = byId('fig-introduction')
  const figMethod = byId('fig-method')
  const figResultsMemory = byId('fig-results-memory')
  const figResultsSota = byId('fig-results-sota')
  const figResultsAblation = byId('fig-results-ablation')
  const figResultsMore = byId('fig-results-more')
  const vc = byId('videosConsistent')
  const vl = byId('videosLong')

  const figureByName = {}
  ;(manifest.figures || []).forEach((f) => {
    figureByName[f.name] = f
  })

  renderFigureGroup(figAbstract, [figureByName['teaser_01.png']])
  renderFigureGroup(figIntroduction, [figureByName['motivation_v2_01.png']])
  renderFigureGroup(figMethod, [figureByName['framework_v3_01.png']])
  renderFigureGroup(figResultsMemory, [figureByName['qualitative_memory_01.png']])
  renderFigureGroup(figResultsSota, [figureByName['qualitative_SOTA_01.png']])
  renderFigureGroup(figResultsAblation, [figureByName['ablation_01.png']])
  renderFigureGroup(figResultsMore, [figureByName['more_cases_01.png']])
  renderVideos(vc, (manifest.videos && manifest.videos.consistent_video_cases) || [])
  renderVideos(vl, (manifest.videos && manifest.videos.general_long_vIdeos) || [])

  installVideoPosterObserver()

  installHeroFlip()
}

main().catch((err) => {
  const el = byId('abstractText')
  el.textContent = 'Failed to load page assets. ' + String(err && err.message ? err.message : err)
})

const lightbox = byId('lightbox')
const lightboxBody = byId('lightboxBody')
const lightboxClose = byId('lightboxClose')

function openLightbox(type, src, title) {
  lightboxBody.innerHTML = ''
  if (type === 'video') {
    const video = document.createElement('video')
    video.controls = true
    video.playsInline = true
    video.preload = 'metadata'
    video.src = src
    video.setAttribute('aria-label', title || 'Video')
    lightboxBody.appendChild(video)
  } else {
    const img = document.createElement('img')
    img.alt = title || 'Image'
    img.src = src
    lightboxBody.appendChild(img)
  }
  lightbox.classList.add('is-open')
  lightbox.setAttribute('aria-hidden', 'false')
  document.body.classList.add('is-lightbox-open')
}

function closeLightbox() {
  lightbox.classList.remove('is-open')
  lightbox.setAttribute('aria-hidden', 'true')
  lightboxBody.innerHTML = ''
  document.body.classList.remove('is-lightbox-open')
}

document.addEventListener('click', (event) => {
  const trigger = event.target.closest('.media-trigger')
  if (trigger) {
    const type = trigger.dataset.type || 'image'
    const src = trigger.dataset.src
    const title = trigger.dataset.title || trigger.querySelector('img,video')?.getAttribute('alt') || ''
    if (src) {
      openLightbox(type, src, title)
    }
    return
  }
  if (event.target === lightbox || event.target.classList.contains('lightbox-backdrop')) {
    closeLightbox()
  }
})

lightboxClose.addEventListener('click', closeLightbox)

document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && lightbox.classList.contains('is-open')) {
    closeLightbox()
  }
})
