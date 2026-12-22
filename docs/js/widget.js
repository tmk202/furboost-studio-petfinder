/**
 * FurBoost Studio — 1-Line Embeddable PetFinder.my Widget Demo (`widget.js`).
 *
 * Demonstrates zero-backend drop-in integration for PetFinder.my listing pages:
 *   <div id="furboost-widget" data-pet-name="Kopi" data-risk="0.68" data-goal="90"></div>
 *   <script src="./js/widget.js"></script>
 */

(function initFurBoostWidget() {
  if (typeof document === "undefined") return;

  function mountAll() {
    const hosts = document.querySelectorAll("[data-furboost-widget]");
    hosts.forEach((el) => {
      if (el.dataset.mounted === "true") return;
      el.dataset.mounted = "true";

      const petName = el.dataset.petName || "Kopi";
      const riskPct = Math.round(Number(el.dataset.risk || 0.64) * 100);
      const goalRM = Number(el.dataset.goal || 90);
      let raisedRM = Number(el.dataset.raised || 40);

      el.innerHTML = `
        <div style="font-family:system-ui,-apple-system,sans-serif;background:#FFFDF9;border:1.5px solid #E5D4BE;border-radius:16px;padding:16px 18px;max-width:440px;color:#231B15;box-shadow:0 6px 20px rgba(35,27,21,0.06);">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;">
            <span style="font-size:11px;font-weight:700;letter-spacing:.06em;text-transform:uppercase;color:#C85A32;">FurBoost Embedded Rescue Widget</span>
            <span style="font-size:11px;font-weight:700;padding:3px 8px;border-radius:999px;background:#FDECE6;color:#9F3818;">Long-Stay Risk: ${riskPct}%</span>
          </div>
          <div style="font-size:15px;font-weight:700;margin-bottom:6px;">Help ${petName} get seen faster on PetFinder.my</div>
          <div style="font-size:13px;color:#5E4E42;line-height:1.45;margin-bottom:12px;">
            Create a PawCard for <strong>your own pet</strong> (RM 10 sandbox) — 90% of net proceeds fund ${petName}'s shelter micro-grant.
          </div>
          <div style="background:#EFE4D4;height:8px;border-radius:999px;overflow:hidden;margin-bottom:6px;">
            <div class="fb-w-bar" style="height:100%;width:${Math.min(100, Math.round((raisedRM / goalRM) * 100))}%;background:linear-gradient(90deg,#2F5D50,#C85A32);transition:width .3s;"></div>
          </div>
          <div style="display:flex;justify-content:space-between;align-items:center;font-size:12px;color:#6B5B4E;margin-bottom:12px;">
            <span class="fb-w-raised">RM ${raisedRM} / RM ${goalRM} funded</span>
            <span>$0.00 server cost • 1-line embed</span>
          </div>
          <div style="display:flex;gap:8px;">
            <button type="button" class="fb-w-btn" style="flex:1;background:#C85A32;color:#fff;border:none;border-radius:10px;padding:9px 12px;font-weight:700;font-size:13px;cursor:pointer;">
              Boost ${petName} (+RM 10 Demo)
            </button>
            <button type="button" class="fb-w-open" style="background:#F2E8DA;color:#231B15;border:1px solid #DFCBB2;border-radius:10px;padding:9px 12px;font-weight:600;font-size:13px;cursor:pointer;">
              Open Studio
            </button>
          </div>
        </div>
      `;

      const bar = el.querySelector(".fb-w-bar");
      const label = el.querySelector(".fb-w-raised");
      const btn = el.querySelector(".fb-w-btn");
      const openBtn = el.querySelector(".fb-w-open");

      btn.addEventListener("click", () => {
        raisedRM = Math.min(goalRM, raisedRM + 10);
        bar.style.width = `${Math.min(100, Math.round((raisedRM / goalRM) * 100))}%`;
        label.textContent = `RM ${raisedRM} / RM ${goalRM} funded (sandbox updated!)`;
        if (raisedRM >= goalRM) {
          btn.textContent = `Goal Reached for ${petName}!`;
          btn.style.background = "#2F5D50";
        }
      });

      openBtn.addEventListener("click", () => {
        const tabBtn = document.querySelector('[data-tab="studio"]');
        if (tabBtn) tabBtn.click();
        window.scrollTo({ top: 0, behavior: "smooth" });
      });
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", mountAll);
  } else {
    mountAll();
  }
  window.FurBoostWidgetMount = mountAll;
})();
