/**
 * FurBoost Studio — HD Collectible Pet Passport & PawCard Canvas Renderer.
 *
 * Generates a print- and Instagram/WhatsApp-ready 900x1180 collectible Pet Passport card
 * 100% client-side using HTML5 Canvas (zero external image generation API costs!).
 */

const THEMES = {
  terracotta: {
    bgTop: "#FFF9F0",
    bgBottom: "#F4E4CE",
    accent: "#C85A32",
    accentDark: "#8F3B1D",
    secondary: "#2F5D50",
    ink: "#231B15",
    muted: "#6B5B4E",
    badgeBg: "#2F5D50",
    frameBorder: "#D9B892",
  },
  emerald: {
    bgTop: "#F5FAF7",
    bgBottom: "#DFECE5",
    accent: "#2F5D50",
    accentDark: "#1C3B32",
    secondary: "#C85A32",
    ink: "#162621",
    muted: "#4F665E",
    badgeBg: "#C85A32",
    frameBorder: "#9DC0B4",
  },
  sunset: {
    bgTop: "#FFF7EE",
    bgBottom: "#F7DEC7",
    accent: "#D97724",
    accentDark: "#9A4D0D",
    secondary: "#2B4C7E",
    ink: "#231910",
    muted: "#6E5845",
    badgeBg: "#2B4C7E",
    frameBorder: "#E5B98A",
  },
};

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function drawCoverImage(ctx, source, x, y, w, h) {
  const sw = source.naturalWidth || source.width;
  const sh = source.naturalHeight || source.height;
  const targetRatio = w / h;
  const srcRatio = sw / sh;
  let sx = 0, sy = 0, cw = sw, ch = sh;
  if (srcRatio > targetRatio) {
    cw = sh * targetRatio;
    sx = (sw - cw) / 2;
  } else {
    ch = sw / targetRatio;
    sy = (sh - ch) / 2;
  }
  ctx.drawImage(source, sx, sy, cw, ch, x, y, w, h);
}

/**
 * Render the collectible PawCard onto a target Canvas.
 */
export function renderPawCardCanvas(targetCanvas, opts) {
  const {
    photoSource,
    petName = "Oyen",
    petTitle = "Certified Kampung Royalty",
    city = "Kuala Lumpur, MY",
    pawpularityScore = 64.2,
    scoreDelta = 0,
    themeKey = "terracotta",
    unlocked = false,
    fundedPetName = "Kopi",
    fundedAmountRM = 10,
    receiptCode = "FB-MY-2026-DEMO",
  } = opts;

  const theme = THEMES[themeKey] || THEMES.terracotta;
  const W = 900;
  const H = 1180;
  targetCanvas.width = W;
  targetCanvas.height = H;
  const ctx = targetCanvas.getContext("2d");

  // Card background gradient
  const grad = ctx.createLinearGradient(0, 0, 0, H);
  grad.addColorStop(0, theme.bgTop);
  grad.addColorStop(1, theme.bgBottom);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, W, H);

  // Subtle decorative passport corner pattern
  ctx.strokeStyle = theme.frameBorder;
  ctx.lineWidth = 4;
  roundRect(ctx, 28, 28, W - 56, H - 56, 36);
  ctx.stroke();

  ctx.strokeStyle = "rgba(35,27,21,0.08)";
  ctx.lineWidth = 1.5;
  roundRect(ctx, 44, 44, W - 88, H - 88, 28);
  ctx.stroke();

  // Header strip
  ctx.fillStyle = theme.accent;
  ctx.font = "700 22px system-ui, -apple-system, sans-serif";
  ctx.fillText("MALAYSIA PET PASSPORT  •  FURBOOST STUDIO", 76, 102);

  // Right status pill
  const pillText = unlocked ? `HD VERIFIED • RM ${fundedAmountRM} RESCUE MATCH` : "FREE PREVIEW";
  ctx.font = "700 18px system-ui, -apple-system, sans-serif";
  const pillW = ctx.measureText(pillText).width + 36;
  ctx.fillStyle = unlocked ? theme.secondary : "rgba(35,27,21,0.12)";
  roundRect(ctx, W - 76 - pillW, 74, pillW, 40, 20);
  ctx.fill();
  ctx.fillStyle = unlocked ? "#FFFFFF" : theme.ink;
  ctx.fillText(pillText, W - 76 - pillW + 18, 100);

  // Main portrait window
  const imgX = 76;
  const imgY = 138;
  const imgW = W - 152;
  const imgH = 610;

  ctx.save();
  roundRect(ctx, imgX, imgY, imgW, imgH, 28);
  ctx.clip();
  if (photoSource) {
    drawCoverImage(ctx, photoSource, imgX, imgY, imgW, imgH);
  } else {
    ctx.fillStyle = "#E5D5C3";
    ctx.fillRect(imgX, imgY, imgW, imgH);
  }

  // Subtle bottom gradient inside photo for badge legibility
  const imgShade = ctx.createLinearGradient(0, imgY + imgH - 180, 0, imgY + imgH);
  imgShade.addColorStop(0, "rgba(0,0,0,0)");
  imgShade.addColorStop(1, "rgba(20,14,10,0.58)");
  ctx.fillStyle = imgShade;
  ctx.fillRect(imgX, imgY + imgH - 180, imgW, 180);

  // Watermark on free preview
  if (!unlocked) {
    ctx.save();
    ctx.translate(W / 2, imgY + imgH / 2);
    ctx.rotate(-0.34);
    ctx.font = "800 54px system-ui, -apple-system, sans-serif";
    ctx.fillStyle = "rgba(255,255,255,0.38)";
    ctx.textAlign = "center";
    ctx.fillText("FURBOOST PREVIEW", 0, 0);
    ctx.font = "600 24px system-ui, -apple-system, sans-serif";
    ctx.fillText("Unlock HD (RM 5–15) to Fund Shelter Rescue", 0, 40);
    ctx.restore();
  }
  ctx.restore();

  // Pawpularity Score floating badge (top-right inside portrait)
  const badgeX = imgX + imgW - 196;
  const badgeY = imgY + 24;
  ctx.fillStyle = "rgba(255, 250, 243, 0.94)";
  roundRect(ctx, badgeX, badgeY, 172, 104, 20);
  ctx.fill();
  ctx.fillStyle = theme.muted;
  ctx.font = "700 15px system-ui, -apple-system, sans-serif";
  ctx.fillText("PAWPULARITY", badgeX + 20, badgeY + 30);
  ctx.fillStyle = theme.accentDark;
  ctx.font = "800 44px system-ui, -apple-system, sans-serif";
  ctx.fillText(`${pawpularityScore.toFixed(1)}`, badgeX + 20, badgeY + 76);
  ctx.fillStyle = theme.muted;
  ctx.font = "600 18px system-ui, -apple-system, sans-serif";
  ctx.fillText("/100", badgeX + 114, badgeY + 76);

  if (scoreDelta > 0.4) {
    ctx.fillStyle = theme.secondary;
    roundRect(ctx, badgeX + 18, badgeY + 84, 136, 26, 13);
    ctx.fill();
    ctx.fillStyle = "#FFFFFF";
    ctx.font = "700 14px system-ui, -apple-system, sans-serif";
    ctx.fillText(`+${scoreDelta.toFixed(1)} GLOW-UP LIFT`, badgeX + 28, badgeY + 102);
  }

  // Pet name & subtitle inside photo bottom-left
  ctx.fillStyle = "#FFFFFF";
  ctx.font = "800 52px Georgia, serif";
  ctx.fillText(petName.slice(0, 22), imgX + 28, imgY + imgH - 64);
  ctx.fillStyle = "rgba(255,248,238,0.92)";
  ctx.font = "600 24px system-ui, -apple-system, sans-serif";
  ctx.fillText(`${petTitle.slice(0, 38)}  •  ${city.slice(0, 24)}`, imgX + 28, imgY + imgH - 28);

  // Lower passport details box
  const infoY = 784;
  ctx.fillStyle = "rgba(255,255,255,0.72)";
  roundRect(ctx, 76, infoY, W - 152, 232, 24);
  ctx.fill();
  ctx.strokeStyle = theme.frameBorder;
  ctx.lineWidth = 2;
  ctx.stroke();

  // Left impact summary
  ctx.fillStyle = theme.secondary;
  ctx.font = "700 18px system-ui, -apple-system, sans-serif";
  ctx.fillText("BUY-ONE-BOOST-ONE RESCUE IMPACT", 108, infoY + 42);

  ctx.fillStyle = theme.ink;
  ctx.font = "700 28px Georgia, serif";
  if (unlocked) {
    ctx.fillText(`Funded RM ${fundedAmountRM} micro-grant for ${fundedPetName}`, 108, infoY + 86);
  } else {
    ctx.fillText(`Ready to fund shelter pet: ${fundedPetName}`, 108, infoY + 86);
  }

  ctx.fillStyle = theme.muted;
  ctx.font = "500 20px system-ui, -apple-system, sans-serif";
  ctx.fillText("Ranked highest marginal long-stay risk by FurBoost Model 2", 108, infoY + 124);
  ctx.fillText("(StratifiedGroupKFold by RescuerID • 100% browser inference)", 108, infoY + 154);

  // Stamp circle on right
  const cx = W - 182;
  const cy = infoY + 116;
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(-0.15);
  ctx.strokeStyle = unlocked ? theme.accent : "rgba(107,91,78,0.45)";
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.arc(0, 0, 68, 0, Math.PI * 2);
  ctx.stroke();
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.arc(0, 0, 56, 0, Math.PI * 2);
  ctx.stroke();
  ctx.fillStyle = unlocked ? theme.accent : theme.muted;
  ctx.textAlign = "center";
  ctx.font = "800 16px system-ui, -apple-system, sans-serif";
  ctx.fillText(unlocked ? "RESCUE" : "PREVIEW", 0, -10);
  ctx.font = "800 22px system-ui, -apple-system, sans-serif";
  ctx.fillText(unlocked ? "VERIFIED" : "STAMP", 0, 14);
  ctx.font = "600 12px system-ui, -apple-system, sans-serif";
  ctx.fillText("PETFINDER.MY", 0, 34);
  ctx.restore();

  // Footer MRZ passport line
  ctx.fillStyle = theme.muted;
  ctx.font = "600 16px ui-monospace, SFMono-Regular, Menlo, monospace";
  const mrz1 = `P<MYS${petName.toUpperCase().replace(/[^A-Z0-9]/g, "").padEnd(16, "<").slice(0, 16)}<<FURBOOST<<PAWPORT<<<<<<<<<<<`;
  const mrz2 = `${receiptCode.toUpperCase().replace(/[^A-Z0-9-]/g, "")}<<SCORE${Math.round(pawpularityScore)}<<HOSTING$0.00<<AI4GOOD2026`;
  ctx.fillText(mrz1, 76, 1068);
  ctx.fillText(mrz2, 76, 1096);
}
