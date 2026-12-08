// Opens a pointer-locked canvas in real Chromium (like EaglercraftX does) and records
// what the page receives from real OS input injected by inject.py. Prints one JSON line.
// usage: node pointer_lock.js <python> <playwright module path>
const [, , PY, PW] = process.argv;
const { chromium } = require(PW);
const { execFileSync } = require('child_process');
const run = s => execFileSync(PY, [__dirname + '/inject.py', s], { stdio: 'inherit' });
const sleep = ms => new Promise(r => setTimeout(r, ms));
const HTML = `<html><body style='margin:0'><canvas id=c width=800 height=600></canvas><script>
window.sx=0; window.sy=0; window.locked=false; window.keys=[]; window.buttons=[]; window.wheel=[];
c.onclick=()=>c.requestPointerLock();
document.addEventListener('pointerlockchange',()=>{window.locked=document.pointerLockElement===c});
document.addEventListener('mousemove',e=>{if(window.locked){sx+=e.movementX; sy+=e.movementY;}});
document.addEventListener('keydown',e=>keys.push('down:'+e.code));
document.addEventListener('keyup',e=>keys.push('up:'+e.code));
document.addEventListener('mousedown',e=>buttons.push('down:'+e.button));
document.addEventListener('mouseup',e=>buttons.push('up:'+e.button));
document.addEventListener('wheel',e=>wheel.push(Math.sign(e.deltaY)));
</script></body></html>`;
(async () => {
  const br = await chromium.launch({ headless: false, args: ['--window-position=0,0', '--window-size=800,700'] });
  try {
    const pg = await br.newPage({ viewport: { width: 800, height: 600 } });
    await pg.setContent(HTML);
    await sleep(1500);
    run('click'); await sleep(800);
    const locked = await pg.evaluate('window.locked');
    await pg.evaluate('window.sx=0;window.sy=0;window.buttons=[]');
    run('look'); await sleep(500);
    const movement = await pg.evaluate('[window.sx, window.sy]');
    run('hold'); await sleep(400);
    console.log(JSON.stringify({ locked, movement, keys: await pg.evaluate('window.keys'),
      buttons: await pg.evaluate('window.buttons'), wheel: await pg.evaluate('window.wheel') }));
  } finally { await br.close(); }
})();
