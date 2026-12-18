
(() => {
  const script=document.currentScript;
  const demo=script?.hasAttribute('data-demo');
  const base=new URL('.',script?.src||document.baseURI);
  const bundled=window.COOKE_ENTRANCE_BUNDLE||{};
  const reduced=matchMedia('(prefers-reduced-motion: reduce)');
  let entering,entered;
  const handshake={entering:new Promise(r=>entering=r),entered:new Promise(r=>entered=r)};
  window.COOKE_INTRO=handshake;
  const root=document.documentElement;
  root.classList.remove('intro-pending');
  const host=demo?document.getElementById('kitchen-stage'):document.body;
  const fromLeaderboard=(()=>{try{const r=new URL(document.referrer);return r.origin===location.origin&&/leaderboard(\.html)?$/.test(r.pathname)}catch{return false}})();
  if(!host||window.COOKE_INTRO_OFF||(!demo&&(reduced.matches||fromLeaderboard))){entering();entered();return}
  const initial=host.querySelector('.ck-initial');
  const research=demo?host.querySelector('.ck-research'):null;
  const overlay=document.createElement('section');
  overlay.className='ck-overlay'+(demo?'':' ck-integrated');
  overlay.setAttribute('aria-label','Kitchen entrance film');
  overlay.innerHTML='<div class="ck-visual" aria-hidden="true"><div class="ck-light"></div><div class="ck-poster"></div><canvas class="ck-gl" hidden></canvas></div><div class="ck-bar" role="group" aria-label="Intro playback"><button class="ck-circle" type="button" data-toggle></button><input class="ck-seek" type="range" min="0" max="9.6" step="0.05" value="0" aria-label="Entrance animation position"><output class="ck-clock" aria-hidden="true">0:00</output><span class="ck-divider"></span><button type="button" data-skip>Skip intro</button><button type="button" data-replay hidden>Replay entrance</button></div><span class="ck-sr" role="status"></span>';
  host.append(overlay);initial?.remove();
  const syncTop=()=>{if(demo||!overlay.isConnected)return;const bar=document.querySelector('.site-top');overlay.style.top=(bar?Math.round(bar.getBoundingClientRect().bottom):0)+'px'};
  const fitPoster=()=>{const p=overlay.querySelector('.ck-poster'),r=overlay.getBoundingClientRect();if(!p||!r.width||!r.height)return;const vs=1000; p.style.backgroundSize='auto '+(102400/vs).toFixed(2)+'%, cover'};
  const syncAll=()=>{syncTop();fitPoster()};
  syncAll();requestAnimationFrame(syncAll);addEventListener('DOMContentLoaded',syncAll,{once:true});addEventListener('resize',syncAll);
  const q=s=>overlay.querySelector(s);
  let canvas=q('canvas');
  const visual=q('.ck-visual'),glow=q('.ck-light'),toggle=q('[data-toggle]'),skip=q('[data-skip]'),replay=q('[data-replay]'),seek=q('input'),clock=q('output'),divider=q('.ck-divider'),status=q('[role=status]');
  const playIcon='<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M6 3.5 16 10 6 16.5z"/></svg>';
  const pauseIcon='<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M5.2 4h3.4v12H5.2zm6.2 0h3.4v12h-3.4z"/></svg>';
  const replayIcon='<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M4.5 5.1A7 7 0 1 1 3 12h2.2a4.9 4.9 0 1 0 1-5.1L9 9.1H2.8V3.3z"/></svg>';
  replay.innerHTML=replayIcon+'Replay entrance';
  let engine=null,phase='loading',time=0,raf=0,prev=null,playing=!reduced.matches;
  let loading=null,attempt=0,visible=!document.hidden,disposed=false,seeking=false,resumeAfterSeek=false;
  const duration=9.6,speed=2.5,pointer={x:0,y:0},goal={x:0,y:0};
  const controls=[toggle,seek,clock,divider,skip];
  const cleanup=new AbortController(),events={signal:cleanup.signal};
  let activeLoad=null,timeout=null;
  const setPlaying=value=>{playing=value;toggle.innerHTML=playing?pauseIcon:playIcon;toggle.setAttribute('aria-label',playing?'Pause intro':'Play intro');toggle.title=playing?'Pause intro':'Play intro'};
  function stopFrame(){cancelAnimationFrame(raf);raf=0;prev=null}
  function lock(active){if(!demo){root.classList.toggle('ck-scroll-lock',active);root.classList.toggle('intro-running',active)}if(research)research.inert=active}
  function releaseEngine(){clearTimeout(timeout);activeLoad?.abort();activeLoad=null;engine?.dispose();engine=null;canvas.hidden=true}
  function finish(userAction=false){
    if(phase==='ended')return;
    phase='ended';attempt++;stopFrame();releaseEngine();lock(false);entering();entered();
    status.textContent='Kitchen entrance complete.';visual.hidden=true;controls.forEach(n=>n.hidden=true);replay.hidden=!demo;overlay.classList.add('ck-ended');overlay.dataset.state='ended';
    if(demo){if(userAction)replay.focus({preventScroll:true})}
    else {
      const hadFocus=overlay.contains(document.activeElement);resizeObserver.disconnect();cleanup.abort();overlay.remove();disposed=true;
      const target=document.getElementById(safeHash());
      if(target)target.scrollIntoView();else if(hadFocus)document.querySelector('main a[href],#app a[href]')?.focus({preventScroll:true});
    }
  }
  function safeHash(){try{return decodeURIComponent(location.hash.slice(1))}catch{return ''}}
  function paint(){
    if(phase!=='scene')return;
    engine.render(time,pointer);
    const fade=Math.min(1,Math.max(0,(time-8.65)/.95));visual.style.opacity=String(1-fade*fade*(3-2*fade));
    seek.value=String(time);seek.style.setProperty('--ck-fill',(time/duration*100)+'%');clock.textContent='0:0'+Math.min(9,Math.floor(time/speed));
    seek.setAttribute('aria-valuetext',time.toFixed(1)+' seconds');
    glow.style.opacity=String(1-Math.min(1,Math.max(0,(time-6.9)/2.2))**2*(3-2*Math.min(1,Math.max(0,(time-6.9)/2.2))));
    if(time>=6.5)entering();
  }
  function frame(now){
    raf=0;if(phase!=='scene'||!visible)return;
    if(prev!==null&&playing&&!seeking)time=Math.min(duration,time+speed*Math.max(0,(now-prev)/1000));
    prev=now;pointer.x+=(goal.x-pointer.x)*.12;pointer.y+=(goal.y-pointer.y)*.12;
    paint();if(time>=duration){finish();return}
    if(playing||Math.abs(goal.x-pointer.x)+Math.abs(goal.y-pointer.y)>.005)raf=requestAnimationFrame(frame);else prev=null;
  }
  function schedule(){if(!raf&&visible&&phase==='scene')raf=requestAnimationFrame(frame)}
  function fadeAway(delay){setTimeout(()=>{if(phase==='ended')return;overlay.style.transition='opacity .7s ease';overlay.style.opacity='0';setTimeout(()=>finish(),720)},delay)}
  function unavailable(){
    if(disposed||phase==='ended')return;
    attempt++;stopFrame();releaseEngine();entering();entered();phase='poster';overlay.dataset.state='poster';
    for(const n of [toggle,seek,clock,divider])n.hidden=true;
    skip.hidden=false;skip.textContent='Enter kitchen';status.textContent='Still view of the kitchen entrance.';
    if(!demo)fadeAway(400);
  }
  async function start(){
    const id=++attempt;phase='loading';overlay.dataset.state='loading';time=0;prev=null;
    if(!canvas.isConnected)return;
    lock(true);overlay.classList.remove('ck-ended');visual.hidden=false;visual.style.opacity='1';
    controls.forEach(n=>n.hidden=false);skip.textContent='Skip intro';replay.hidden=true;
    setPlaying(true);seek.value='0';seek.style.setProperty('--ck-fill','0%');clock.textContent='0:00';status.textContent='';
    const old=q('canvas');const fresh=document.createElement('canvas');fresh.className='ck-gl';fresh.hidden=true;old.replaceWith(fresh);canvas=fresh;
    const controller=new AbortController();activeLoad=controller;
    timeout=setTimeout(()=>{if(attempt===id&&phase==='loading')unavailable()},9500);
    try{
      loading??=import(bundled.module||new URL('scene.js?v=20261203gl',base).href);
      const mod=await loading;if(id!==attempt)return;
      const app=await mod.createEntrance(fresh,bundled.assets||{},controller.signal);
      if(id!==attempt){app.dispose();return}
      clearTimeout(timeout);engine=app;phase='scene';overlay.dataset.state='scene';
      fresh.addEventListener('webglcontextlost',event=>{event.preventDefault();if(phase==='scene')unavailable()},{once:true,signal:controller.signal});
      fresh.hidden=false;overlay.classList.add('ck-live');paint();schedule();
    }catch(error){if(id===attempt){console.warn('Kitchen entrance is using its still view.',error?.message);unavailable()}}
  }
  toggle.addEventListener('click',()=>{setPlaying(!playing);prev=null;schedule()},events);
  skip.addEventListener('click',()=>finish(true),events);
  replay.addEventListener('click',()=>{start();toggle.focus({preventScroll:true})},events);
  seek.addEventListener('pointerdown',()=>{resumeAfterSeek=playing;seeking=true},events);
  const endSeek=()=>{if(!seeking)return;seeking=false;setPlaying(resumeAfterSeek);prev=null;schedule()};
  window.addEventListener('pointerup',endSeek,events);window.addEventListener('pointercancel',endSeek,events);
  seek.addEventListener('input',()=>{time=Number(seek.value);prev=null;if(time>=duration)finish(true);else{paint();schedule()}},events);
  overlay.addEventListener('pointermove',e=>{if(e.pointerType!=='mouse'||!playing||reduced.matches)return;const r=overlay.getBoundingClientRect();goal.x=2*(e.clientX-r.left)/r.width-1;goal.y=1-2*(e.clientY-r.top)/r.height;schedule()},events);
  overlay.addEventListener('pointerleave',()=>{goal.x=goal.y=0;schedule()},events);
  window.addEventListener('keydown',e=>{if(e.key==='Escape'&&phase!=='ended'){e.preventDefault();finish(true)}},events);
  document.addEventListener('visibilitychange',()=>{visible=!document.hidden;stopFrame();if(visible)schedule()},events);
  const resizeObserver=new ResizeObserver(()=>{if(phase==='scene')paint()});resizeObserver.observe(overlay);
  reduced.addEventListener('change',()=>{if(reduced.matches)finish()},events);
  window.addEventListener('pagehide',event=>{if(!event.persisted){disposed=true;resizeObserver.disconnect();cleanup.abort();stopFrame();releaseEngine()}},events);
  const weak=(()=>{const c=navigator.connection;return !!(c&&(c.saveData||/(^|-)2g$/.test(c.effectiveType||'')))||(navigator.deviceMemory>0&&navigator.deviceMemory<=2)})();
  if(reduced.matches||(!demo&&location.hash)){finish()}else if(weak&&!demo){lock(true);unavailable()}else{start()}
})();
