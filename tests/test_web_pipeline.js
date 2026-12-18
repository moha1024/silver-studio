/* تست هسته‌ی جاوااسکریپت index.html با همان فیکسچر تست پایتون
   اجرا:  node tests/test_web_pipeline.js
*/
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const html = fs.readFileSync(path.join(__dirname, '..', 'index.html'), 'utf8');
const m = html.match(/<script id="pipeline-core">([\s\S]*?)<\/script>/);
if (!m) { console.error('pipeline-core not found'); process.exit(1); }
const SS = vm.runInNewContext(m[1] + '; SilverStudio;', {});

function makeSyntheticRing(size = 1000) {
  const cx = 380, cy = 430, outerR = 240, innerR = 150;
  const gemR = 58, gemCx = cx, gemCy = cy - (outerR + innerR) / 2;
  const data = new Uint8ClampedArray(size * size * 4);
  const product = new Uint8Array(size * size);
  const gemMask = new Uint8Array(size * size);
  const ringMask = new Uint8Array(size * size);

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const i = y * size + x, p = i * 4;
      const nx = (x - size / 2) / size, ny = (y - size / 2) / size;
      const vignette = 1 - 0.04 * (nx * nx + ny * ny);
      let r = 205 * vignette, g = 186 * vignette, b = 168 * vignette;

      const dist = Math.hypot(x - cx, y - cy);
      const inRing = dist <= outerR && dist >= innerR;
      const gemDist = Math.hypot(x - gemCx, y - gemCy);
      const inGem = gemDist <= gemR;

      if (inRing) {
        const angle = Math.atan2(y - cy, x - cx);
        const engraving = Math.sin(angle * 60) > 0 ? 1 : 0;
        const silverL = 150 + engraving * 45 - ((dist - innerR) / (outerR - innerR)) * 18;
        r = silverL - 6; g = silverL + 4; b = silverL + 14;
      }
      if (inGem) {
        const shine = 170 + 60 * Math.sin((x + y) / 9);
        r = shine; g = shine * 0.25; b = shine * 0.35;
      }
      data[p] = r; data[p + 1] = g; data[p + 2] = b; data[p + 3] = 255;
      if (inRing || inGem) product[i] = 255;
      if (inGem) gemMask[i] = 255;
      if (inRing) ringMask[i] = 255;
    }
  }
  return { img: { width: size, height: size, data }, product, gemMask, ringMask };
}

function hsvOf(img, sel) {
  let satSum = 0, hueSumX = 0, hueSumY = 0, cnt = 0;
  const { width, height, data } = img;
  for (let i = 0; i < width * height; i++) {
    if (!sel(i)) continue;
    const p = i * 4, r = data[p], g = data[p + 1], b = data[p + 2];
    const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
    let hue = 0;
    if (mx !== mn) {
      const d = mx - mn;
      if (mx === r) hue = ((g - b) / d) % 6;
      else if (mx === g) hue = (b - r) / d + 2;
      else hue = (r - g) / d + 4;
      hue = ((hue * 60) / 2 + 360) % 180;
    }
    satSum += mx > 0 ? 255 * (mx - mn) / mx : 0;
    hueSumX += Math.cos(hue * Math.PI / 90); hueSumY += Math.sin(hue * Math.PI / 90);
    cnt++;
  }
  return { sat: satSum / cnt, hue: ((Math.atan2(hueSumY, hueSumX) * 90 / Math.PI) + 180) % 180 };
}

function silverLap(img, sel) {
  const { width: w, height: h, data } = img;
  const g = new Float32Array(w * h);
  for (let i = 0, p = 0; i < w * h; i++, p += 4) g[i] = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
  let sum = 0, cnt = 0;
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const i = y * w + x;
    if (!sel(i)) continue;
    sum += Math.abs(4 * g[i] - g[i - 1] - g[i + 1] - g[i - w] - g[i + w]);
    cnt++;
  }
  return sum / cnt;
}

function erodeMask(mask, w, h, r) {
  return SS.erode(mask, w, h, r);
}

function bgL(img, box) {
  const { width: w, data } = img;
  const { L } = SS.rgbToLab(img);
  let sum = 0, cnt = 0;
  for (let y = box[1]; y < box[3]; y++) for (let x = box[0]; x < box[2]; x++) { sum += L[y * w + x]; cnt++; }
  return sum / cnt;
}

let failures = 0;
function check(name, cond, detail) {
  console.log((cond ? 'PASS' : 'FAIL') + '  ' + name + (detail ? '  (' + detail + ')' : ''));
  if (!cond) failures++;
}

const { img, product, gemMask, ringMask } = makeSyntheticRing(1000);
const cfg = Object.assign({}, SS.DEFAULT_CONFIG, { mode: 'studio', outputSize: 1000, margin: 0.12, sharpen: 'always' });

// 1) کادربندی
const probe = new Uint8Array(1000 * 1000);
for (let y = 400; y < 800; y++) for (let x = 300; x < 700; x++) probe[y * 1000 + x] = 255;
const canvas = SS.compose({ width: 1000, height: 1000, data: new Uint8ClampedArray(1000 * 1000 * 4).fill(30) },
  probe, SS.maskToSoft(probe, 1000, 1000), [240, 240, 240], cfg);
let minX = 1e9, minY = 1e9, maxX = -1, maxY = -1;
for (let y = 0; y < 1000; y++) for (let x = 0; x < 1000; x++) {
  const p = (y * 1000 + x) * 4;
  if (canvas.data[p] < 200) { if (x < minX) minX = x; if (x > maxX) maxX = x; if (y < minY) minY = y; if (y > maxY) maxY = y; }
}
const cxOut = (minX + maxX) / 2, cyOut = (minY + maxY) / 2;
const marginOut = Math.min(minX, minY, 999 - maxX, 999 - maxY);
check('کادربندی: مرکز', Math.abs(cxOut - 500) <= 2 && Math.abs(cyOut - 500) <= 2, `(${cxOut},${cyOut})`);
check('کادربندی: فاصله تا کادر', Math.abs(marginOut - 120) <= 3, `${marginOut}px (هدف 120)`);

// 2 و 3 و 4) پایپ‌لاین کامل
const out = SS.processImage(img, product, null, cfg);

const gemIn = erodeMask(gemMask, 1000, 1000, 7);
const gemInStats = hsvOf(img, i => gemIn[i] > 0);
const outHsvSel = i => {
  const p = i * 4, r = out.data[p], g = out.data[p + 1], b = out.data[p + 2];
  const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
  const sat = mx > 0 ? 255 * (mx - mn) / mx : 0;
  if (sat <= 120) return false;
  let hue = 0;
  if (mx !== mn) {
    const d = mx - mn;
    if (mx === r) hue = ((g - b) / d) % 6;
    else if (mx === g) hue = (b - r) / d + 2;
    else hue = (r - g) / d + 4;
    hue = ((hue * 60) / 2 + 360) % 180;
  }
  return hue < 15 || hue > 168;
};
const gemOut = erodeMask(new Uint8Array(Array.from({ length: 1000 * 1000 }, (_, i) => outHsvSel(i) ? 255 : 0)), 1000, 1000, 2);
let gemCount = 0; for (let i = 0; i < gemOut.length; i++) if (gemOut[i]) gemCount++;
check('نگین در خروجی پیدا شد', gemCount > 0, `${gemCount} پیکسل`);
const gemOutStats = hsvOf(out, i => gemOut[i] > 0);
check('حفظ اشباع نگین', Math.abs(gemOutStats.sat - gemInStats.sat) < 30, `${gemInStats.sat.toFixed(0)} -> ${gemOutStats.sat.toFixed(0)}`);
let hueDiff = Math.abs(gemOutStats.hue - gemInStats.hue);
hueDiff = Math.min(hueDiff, 180 - hueDiff);
check('حفظ ته‌رنگ نگین', hueDiff < 12, `${gemInStats.hue.toFixed(1)} -> ${gemOutStats.hue.toFixed(1)}`);

const ringIn = erodeMask(ringMask, 1000, 1000, 7);
const satIn = hsvOf(img, i => ringIn[i] > 0).sat;
const outLab = SS.rgbToLab(out);
let satSum = 0, cnt = 0;
for (let i = 0; i < 1000 * 1000; i++) {
  if (outLab.L[i] > 120 && outLab.L[i] < 235) {
    const da = outLab.A[i] - 128, db = outLab.B[i] - 128;
    satSum += Math.sqrt(da * da + db * db); cnt++;
  }
}
const satOut = satSum / cnt;
check('خنثی‌شدن نقره', satOut < satIn, `${satIn.toFixed(0)} -> ${satOut.toFixed(0)}`);

const bgIn = bgL(img, [0, 0, 80, 80]);
const bgOut = bgL(out, [0, 0, 60, 60]);
check('روشن‌شدن پس‌زمینه', bgOut > bgIn + 25, `${bgIn.toFixed(0)} -> ${bgOut.toFixed(0)}`);

// 5) شارپ فقط روی محصول
const silverSel = i => ringIn[i] > 0;
const enhanced = SS.enhanceQuality(img, product, cfg);
const sharpIn = silverLap(img, silverSel);
const sharpOut = silverLap(enhanced, silverSel);
check('شارپ‌شدن نقره', sharpOut > sharpIn, `${sharpIn.toFixed(2)} -> ${sharpOut.toFixed(2)}`);

// 6) روشنایی محصول
const pbCfg = Object.assign({}, SS.DEFAULT_CONFIG, { mode: 'studio', productBrightness: 0.4 });
const { L: Lin } = SS.rgbToLab(img);
const brightened = SS.brightenProduct(img, product, pbCfg);
const { L: Lout } = SS.rgbToLab(brightened);
let linSum = 0, loutSum = 0, lcnt = 0;
for (let i = 0; i < 1000 * 1000; i++) if (ringIn[i] > 0) { linSum += Lin[i]; loutSum += Lout[i]; lcnt++; }
const dL = loutSum / lcnt - linSum / lcnt;
check('روشن‌شدن محصول', dL > 15, `ΔL = ${dL.toFixed(1)}`);
const untouched = SS.brightenProduct(img, product, Object.assign({}, SS.DEFAULT_CONFIG));
let same = true;
for (let i = 0; i < untouched.data.length; i++) if (untouched.data[i] !== img.data[i]) { same = false; break; }
check('روشنایی صفر = بدون تغییر', same);


// 7) کراپ ساده — بدون تغییر رنگ و کیفیت
const cropCfg = (ratio) => Object.assign({}, SS.DEFAULT_CONFIG, { mode: 'crop', margin: 0.12, aspectRatio: ratio });
const probe2 = new Uint8Array(1000 * 1000);
for (let y = 400; y < 800; y++) for (let x = 300; x < 700; x++) probe2[y * 1000 + x] = 255;
const uniq = { width: 1000, height: 1000, data: new Uint8ClampedArray(1000 * 1000 * 4) };
for (let i = 0; i < 1000 * 1000; i++) { uniq.data[i * 4] = i % 251; uniq.data[i * 4 + 1] = (i * 7) % 251; uniq.data[i * 4 + 2] = (i * 13) % 251; uniq.data[i * 4 + 3] = 255; }

const sq = SS.processImage(uniq, probe2, null, cropCfg(1));
check('کراپ مربع: ابعاد', sq.width === 527 && sq.height === 527, `${sq.width}x${sq.height}`);
let bx0 = 1e9, by0 = 1e9, bx1 = -1, by1 = -1;
for (let y = 0; y < sq.height; y++) for (let x = 0; x < sq.width; x++) {
  if (probe2[(y + 337) * 1000 + (x + 237)] > 127) { if (x < bx0) bx0 = x; if (x > bx1) bx1 = x; if (y < by0) by0 = y; if (y > by1) by1 = y; }
}
check('کراپ مربع: محصول در مرکز', Math.abs((bx0 + bx1) / 2 - (sq.width - 1) / 2) <= 1 && Math.abs((by0 + by1) / 2 - (sq.height - 1) / 2) <= 1);

const ws = SS.processImage(uniq, probe2, null, cropCfg(16 / 9));
check('کراپ 16:9: نسبت ابعاد', Math.abs(ws.width / ws.height - 16 / 9) < 0.01, `${ws.width}x${ws.height}`);
const hs = SS.processImage(uniq, probe2, null, cropCfg(4 / 3));
check('کراپ 4:3: نسبت ابعاد', Math.abs(hs.width / hs.height - 4 / 3) < 0.01, `${hs.width}x${hs.height}`);

let identical = true;
for (let y = 420; y < 780; y += 7) for (let x = 320; x < 680; x += 7) {
  const p = ((y - 337) * sq.width + (x - 237)) * 4, q = (y * 1000 + x) * 4;
  if (sq.data[p] !== uniq.data[q] || sq.data[p + 1] !== uniq.data[q + 1] || sq.data[p + 2] !== uniq.data[q + 2]) { identical = false; }
}
check('کراپ: پیکسل‌ها دست‌نخورده', identical);

process.exit(failures ? 1 : 0);
