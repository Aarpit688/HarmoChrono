// A conceptual view of one stream. The diagram controls never change the listening tracks.
(() => {
  const root = document.getElementById('architecture');
  const svg = root.querySelector('#signal');
  const steps = [...root.querySelectorAll('.steps button')];
  const variants = {
    pro: {depth: 8, width: 384, poles: 8, attention: '64, 160 and 256'},
    base: {depth: 6, width: 320, poles: 4, attention: '48 and 192'},
  };
  const framing = {
    48: {fft: 2048, bands: 46},
    16: {fft: 640, bands: 30},
  };
  let variant = 'pro', khz = 48, stage = 2;
  const reduce = matchMedia('(prefers-reduced-motion: reduce)');
  let running = !reduce.matches, visible = false;

  // The five drawings occupy equal columns in the SVG and the keyboard controls.
  const series = (length, draw) => Array.from({length}, (_, i) => draw(i)).join('');
  const gradients = `
    <defs>
      <linearGradient id="flow">
        <stop stop-color="#b491ff"/><stop offset=".36" stop-color="#90bcff"/>
        <stop offset=".65" stop-color="#66ecd9"/><stop offset="1" stop-color="#87efb2"/>
      </linearGradient>
      <linearGradient id="slab" x2=".7" y2="1">
        <stop stop-color="#113845"/><stop offset=".65" stop-color="#21696b"/><stop offset="1" stop-color="#44b99c"/>
      </linearGradient>
      <linearGradient id="side">
        <stop stop-color="#16505c"/><stop offset=".49" stop-color="#1b8a8d"/><stop offset=".51" stop-color="#124350"/><stop offset="1" stop-color="#082325"/>
      </linearGradient>
      <linearGradient id="edge">
        <stop stop-color="#75b5f4"/><stop offset=".5" stop-color="#9bffea"/><stop offset="1" stop-color="#40bdad"/>
      </linearGradient>
      <linearGradient id="glass" x2="0" y2="1">
        <stop stop-color="#b3b9ff"/><stop offset=".5" stop-color="#687fd5"/><stop offset="1" stop-color="#132b49"/>
      </linearGradient>
      <linearGradient id="tape" x2="0" y2="1">
        <stop stop-color="#baf9d1"/><stop offset=".45" stop-color="#62e7bc"/><stop offset="1" stop-color="#167472"/>
      </linearGradient>
      ${['#a478ff','#829dff','#47ecce','#42efc7','#86faba'].map((color,i) =>
        `<radialGradient id="halo${i}"><stop stop-color="${color}" stop-opacity=".32"/><stop offset="1" stop-color="${color}" stop-opacity="0"/></radialGradient>`
      ).join('')}
    </defs>`;

  function waveform(clean) {
    const color = clean ? '#86efbb' : '#c3a8ff';
    return series(43, i => {
      const x = (i-21)*4;
      const envelope = 50*Math.exp(-(((i-13)/4)**2)) + 34*Math.exp(-(((i-28)/5)**2));
      const edge = Math.sin(Math.PI*i/42);
      const h = 1.5 + envelope*(.78+.22*Math.cos(i*2)) +
        (clean ? 3 : 32) * edge * (.58+.42*Math.sin(i*i*.78));
      return `<path d="M${x} ${-h}v${h*2}" stroke="${color}" stroke-width="2.5" stroke-linecap="round">
        <animateTransform attributeName="transform" type="scale" values="1 1;1 .65;1 1" begin="-${(i%11)*.11}s" dur="1.6s" repeatCount="indefinite"/>
      </path>`;
    });
  }

  // A bank of frequency channels, seen at an angle.
  function bands(count) {
    return series(count,i => {
      const f=i/(count-1);
      const x=-72+132*f;
      const height=16+Math.sin(Math.PI*f)**.65*(50+33*Math.sin(10*f)+18*Math.sin(25*f));
      const y=53-44*f;
      const width=115/count;
      return `<g transform="translate(${x} ${y})">
        <path d="M0 0v${-height}l${width} 1v${height}Z" fill="url(#glass)"/>
        <path d="M${width} 1v${-height}l10 -5v${height}Z" fill="#315782" opacity=".65"/>
        <path d="M0 ${-height}l10 -5 3 1 -10 5Z" fill="#d0d8ff"/>
      </g>`;
    });
  }

  function stack(depth) {
    const plate = 'M-91 -3L-6 -43Q0 -46 6 -43L91 -3Q97 0 91 3L6 43Q0 46 -6 43L-91 3Q-97 0 -91 -3Z';
    const layers = series(depth,i => {
      const y = (depth-1)*7-14*i;
      return `<g transform="translate(0 ${y})">
        <path d="M-94 0v6Q-94 9 -90 10L-6 50Q0 53 6 50L90 10Q94 9 94 6V0Z" fill="url(#side)" stroke="#0b282f"/>
        <path d="${plate}" fill="url(#slab)" stroke="url(#edge)" stroke-width="1.5"/>
        <path d="M-75 14l14 7" stroke="#afffee" stroke-width="2" opacity=".7"/>
        <circle cx="54" cy="24" r="1.9" fill="#b4ffdb"/>
      </g>`;
    });
    return layers + `<g transform="translate(0 ${-(depth-1)*7}) scale(1 .48) rotate(45)">
      ${series(9,i=>`<path d="M${i*14-56} -62v124M-62 ${i*14-56}h124" stroke="#bcffee" stroke-opacity=".17"/>`)}
      <rect x="-39" y="-39" width="78" height="78" rx="13" fill="#113338" stroke="#8fffe0" stroke-width="2"/>
      <image href="mark.svg" x="-38" y="-38" width="76" height="76"/>
    </g>`;
  }

  function decoder() {
    return series(26,i => {
      const t = i/25;
      // Curves converge from the band representation towards a single signal.
      const y = 85*t-42;
      return `<path d="M-79 ${y*.55}C-34 ${y-143+82*t} -10 ${132-134*t} 22 ${32-64*t} S55 ${-51+116*t} 80 0"
        fill="none" stroke="url(#tape)" stroke-width="1.7"/>`;
    });
  }

  function diagram() {
    const drawings = [waveform(false),bands(framing[khz].bands),stack(variants[variant].depth),decoder(),waveform(true)];
    svg.innerHTML = gradients +
      `<path d="M27 135H1073" stroke="url(#flow)" stroke-opacity=".36" stroke-width="1.3"/>
       ${series(4,i=>`<path d="M${216+i*220} 128l7 7 -7 7" fill="none" stroke="#b5d3d8" stroke-width="1.7"/>`)}
       ${drawings.map((drawing,i)=>`<g transform="translate(${110+i*220} 135)">
         <ellipse class="aura" cx="0" cy="0" rx="${i===2 ? 175:133}" ry="130" fill="url(#halo${i})"/>
         ${drawing}
       </g>`).join('')}
       ${series(4,i=>`<g>
         <animateMotion path="M18 135H1082" dur="4s" begin="-${i}s" repeatCount="indefinite"/>
         <circle r="11" fill="#b3fcff" opacity=".09"/>
         <circle r="5" fill="#b3fcff" opacity=".28"/>
         <circle r="2.5" fill="white"/>
       </g>`)}`;
    setMotion();
  }

  function setStage(index) {
    stage = index;
    const {depth,width,poles,attention} = variants[variant];
    const {fft,bands} = framing[khz];
    const hop = khz*10;
    const overlap = (fft-hop)/khz;
    const stages = [
      ['10 ms hop','Causal STFT','Frame the incoming sound',
        `Every 10 ms, ${hop} new samples enter a ${fft}-sample Hann window. A Fourier transform measures amplitude and phase in ${fft/2+1} frequency bins.`],
      [`${bands} bands`,'Band encoder','Group nearby frequencies',
        `The encoder groups the spectrum into ${bands} bands of different widths. Each band becomes a vector of ${width} values that the model can track over time.`],
      [`${depth} blocks`,'X-SSM  /  GQA  /  Bi-HSSD','Track speech across time and frequency',
        `Each block uses ${poles} memory poles to track changes over time and shares information across bands. Selected blocks also attend to windows of ${attention} frames.`],
      ['2-frame lookahead','Complex decoder','Estimate what to remove',
        'The decoder predicts a complex mask and a bounded residual. With two frames of lookahead, it adjusts both the level and phase of each frequency bin.'],
      [`${khz} kHz mono`,'Inverse STFT','Rebuild the voice',
        `The inverse transform turns the correction into audio. Overlap-add smooths the frame boundaries, and the SDK adds the correction to the aligned input in ${hop}-sample steps.`],
    ];
    steps.forEach((button,i) => {
      button.setAttribute('aria-pressed',i === index);
      button.querySelector('small').textContent = stages[i][0];
      button.setAttribute('aria-label',button.firstChild.textContent+', '+stages[i][0]);
    });
    svg.querySelectorAll('.aura').forEach((el,i) => el.style.opacity = i===index ? 1 : .38);
    const [spec,tech,title,body] = stages[index];
    root.querySelector('#stage-number').textContent = `0${index+1}  /  ${tech}  ·  ${spec}`;
    root.querySelector('#stage-title').textContent = title;
    root.querySelector('#stage-description').textContent = body;
    root.querySelector('#total-delay').textContent = (overlap+20).toFixed(2);
    root.querySelector('#delay-parts').textContent = Number(overlap.toFixed(2))+' ms + 20 ms lookahead';
  }

  function setMotion() {
    if (running && visible && !document.hidden) svg.unpauseAnimations();
    else svg.pauseAnimations();
    const control = root.querySelector('#motion');
    control.title = running ? 'Pause animation' : 'Play animation';
    control.setAttribute('aria-label',control.title);
    control.querySelector('use').setAttribute('href',running ? '#pause' : '#play');
  }

  function update() {
    root.querySelectorAll('[data-variant]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.variant===variant));
    root.querySelectorAll('[data-khz]').forEach(b=>b.setAttribute('aria-pressed',+b.dataset.khz===khz));
    diagram();
    setStage(stage);
  }

  root.querySelectorAll('[data-variant]').forEach(b=>b.onclick=()=>{variant=b.dataset.variant;update();});
  root.querySelectorAll('[data-khz]').forEach(b=>b.onclick=()=>{khz=+b.dataset.khz;update();});
  steps.forEach((button,i)=>button.onclick=()=>setStage(i));
  root.querySelector('#motion').onclick = () => {running=!running;setMotion();};
  document.addEventListener('visibilitychange',setMotion);
  reduce.addEventListener('change',()=>{running=!reduce.matches;setMotion();});
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    setMotion();
  }).observe(svg);
  update();
})();
