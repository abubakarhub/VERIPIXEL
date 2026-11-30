/* Exercise the built app against its actual local API. Only cases created here are removed. */
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || "playwright");

async function main() {
  const base = process.env.VERIPIXEL_URL || "http://127.0.0.1:8000";
  const browser = await chromium.launch({headless:true, channel:process.env.BROWSER_CHANNEL || "chrome"});
  const page = await browser.newPage({viewport:{width:1440,height:950},deviceScaleFactor:1});
  page.setDefaultTimeout(15000);
  const created = [];
  const errors = [];
  page.on("pageerror",error=>errors.push(error.message));
  const nav = name=>page.getByRole("navigation").getByRole("link",{name,exact:true}).click();
  async function waitForCase(endpoint, action) {
    const completing=page.waitForResponse(r=>r.url()===base+endpoint&&r.request().method()==="POST");
    await action();
    const response=await completing;
    assert.equal(response.status(),200,await response.text());
    const obj=await response.json();
    created.push(obj.analysis?.id || obj.id);
    return obj;
  }
  try {
    await page.goto(base,{waitUntil:"networkidle"});
    await page.getByRole("heading",{name:"Workspace overview"}).waitFor();
    await page.getByText("Engine online",{exact:true}).waitFor();
    await page.getByRole("button",{name:"Next sample"}).click();
    await page.getByRole("heading",{name:"Alpine landscape"}).waitFor();
    await page.getByRole("button",{name:"Previous sample"}).click();
    await page.getByRole("heading",{name:"Launchpad at dusk"}).waitFor();
    await page.getByRole("button",{name:"Preview Repeating facade"}).click();
    await page.getByRole("heading",{name:"Repeating facade"}).waitFor();
    await page.getByRole("button",{name:"Preview Launchpad at dusk"}).click();
    await page.getByRole("heading",{name:"Launchpad at dusk"}).waitFor();
    await page.waitForFunction(()=>document.getAnimations().every(a=>a.playState!=="running"));
    if (process.env.CAPTURE_OVERVIEW) await page.screenshot({path:process.env.CAPTURE_OVERVIEW});
    await page.getByRole("button",{name:"Inspect sample"}).click();
    const sample=await waitForCase("/api/analyze",()=>page.getByRole("button",{name:"Run analysis"}).click());
    await page.getByRole("heading",{name:sample.filename,exact:true}).waitFor();
    await page.getByRole("region",{name:"AI image check"}).waitFor();
    assert.ok(["verified_ai","likely_ai","inconclusive","unavailable"].includes(sample.ai_origin.status));
    if (sample.ai_origin.score != null) {
      const score=page.getByRole("region",{name:"AI image check"}).locator(".an-ai-score");
      assert.equal(await score.textContent(),`${(sample.ai_origin.score*100).toFixed(1)} out of 100`);
      assert.equal(await score.evaluate(el=>getComputedStyle(el).fontWeight),"700");
      assert.equal(await score.evaluate(el=>getComputedStyle(el).color),"rgb(255, 145, 145)");
    }
    if (sample.ai_origin.status==="inconclusive") {
      await page.getByText("Inconclusive means VeriPixel is unsure whether AI made this image.",{exact:true}).waitFor();
    }
    if (!sample.ai_training.label && !sample.ai_training.match) {
      await page.getByRole("button",{name:"Label real photo"}).click();
      await page.getByText("Used for local training as a real photo.",{exact:true}).waitFor();
      await page.getByRole("button",{name:"Remove label"}).click();
      await page.getByText(/Waiting for a label/).waitFor();
    }
    assert.equal(sample.fusion.highlight_pixels,0);
    await page.getByText("No colored marks in this view").waitFor();
    await page.getByLabel("Evidence layer").selectOption("local_edits");
    await page.getByRole("heading",{name:"Splice and exposure evidence colors"}).waitFor();
    assert.ok(sample.maps.local_edits);
    await page.getByLabel("Evidence layer").selectOption("fusion_raw");
    await page.getByRole("heading",{name:"Unfiltered evidence colors"}).waitFor();
    await page.getByLabel("Evidence layer").selectOption("noise");
    const split = page.getByLabel("Original and evidence split position");
    const track = await split.boundingBox();
    assert.ok(track);
    const cdp = await page.context().newCDPSession(page);
    await cdp.send("Emulation.setCPUThrottlingRate",{rate:4});
    try {
      const y=track.y+track.height/2;
      await page.mouse.move(track.x+track.width*.15,y);
      await page.mouse.down();
      for (const fraction of [.38,.74,.27]) {
        await page.mouse.move(track.x+track.width*fraction,y,{steps:12});
        await page.waitForFunction(target=>{
          const input=document.querySelector(".an-split");
          const frame=document.querySelector(".an-frame").getBoundingClientRect();
          const divider=document.querySelector(".an-divider").getBoundingClientRect();
          const rendered=(divider.left+divider.width/2-frame.left)/frame.width*100;
          const clip=parseFloat(document.querySelector(".an-layer").style.clipPath.split(" ").at(-1));
          return Math.abs(input.valueAsNumber-target)<1 &&
            Math.abs(rendered-input.valueAsNumber)<.2 && clip===input.valueAsNumber;
        },fraction*100);
      }
    } finally {
      await page.mouse.up();
      await cdp.send("Emulation.setCPUThrottlingRate",{rate:1});
      await cdp.detach();
    }
    await page.getByLabel("Image zoom").selectOption("150");
    await split.focus();
    const beforeKey=Number(await split.inputValue());
    await page.keyboard.press("ArrowRight");
    assert.equal(Number(await split.inputValue()),beforeKey+1);
    await nav("Copy-Move Lab");
    await page.getByRole("group",{name:"Choose detector"}).waitFor();
    await nav("Forensic Analysis");
    await page.getByRole("img",{name:/Luminance distribution/}).waitFor();
    await nav("Manipulation Simulator");
    const simulation=await waitForCase("/api/simulate",()=>page.getByRole("button",{name:"Simulate and analyze"}).click());
    await page.getByLabel("Compare with original").selectOption("truth");
    await page.getByRole("button",{name:"Inspect analysis"}).click();
    await page.getByRole("heading",{name:simulation.analysis.filename}).waitFor();
    await nav("Benchmark");
    await page.getByRole("button",{name:"Run benchmark"}).waitFor();
    if(process.env.RUN_BENCHMARK==="1") {
      const launched=page.waitForResponse(r=>r.url()===base+"/api/benchmark"&&r.request().method()==="POST");
      await page.getByRole("button",{name:"Run benchmark"}).click();
      const job=await (await launched).json();
      assert.ok(job.id);
      await page.waitForFunction(async id=>{
        const state=await (await fetch("/api/benchmark/"+id)).json();
        if(state.status==="failed")throw new Error(state.message);
        return state.status==="completed";
      },job.id,{polling:850,timeout:180000});
      console.log("PASS: background quick benchmark submitted from the dashboard completed.");
    }
    const benchmark = await (await page.request.get(base+"/api/benchmark/latest")).json();
    if(benchmark?.status==="completed") {
      const [[tn,fp],[fn,tp]] = benchmark.result.metrics.fusion.confusion_matrix;
      await page.getByText(`Weighted fusion flagged ${fp} of ${tn+fp} scored clean images and caught ${tp} of ${fn+tp} scored edits.`, {exact:true}).waitFor();
      await page.getByRole("button",{name:/^localization$/i}).click();
      await page.getByRole("columnheader",{name:"Mean IoU"}).waitFor();
    }
    await nav("Reports");
    const record=page.locator(".report-row").filter({hasText:sample.id.slice(0,8).toUpperCase()});
    const reportPromise=page.waitForEvent("download");
    await record.getByRole("link",{name:"PDF"}).click();
    const report=await reportPromise;
    const bytes=await fs.readFile(await report.path());
    assert.equal(bytes.subarray(0,4).toString(),"%PDF");
    await record.getByRole("button",{name:/Delete /}).click();
    await record.getByRole("button",{name:"Delete case",exact:true}).click();
    await record.waitFor({state:"detached"});
    assert.equal((await page.request.get(base+"/api/analysis/"+sample.id)).status(),404);
    await nav("Overview");
    await page.getByRole("button",{name:"New analysis"}).click();
    await page.getByLabel("Choose image file").setInputFiles(path.resolve(__dirname,"../samples/facade.png"));
    const upload=await waitForCase("/api/analyze",()=>page.getByRole("button",{name:"Run analysis"}).click());
    assert.equal(upload.image_format,"PNG");
    assert.equal(upload.detectors.ela.applicable,false);
    await page.reload();
    await page.getByRole("heading",{name:"facade.png",exact:true}).waitFor();
    await nav("Overview");
    await page.getByRole("button",{name:"Preview Duplicated rocket"}).click();
    await page.getByRole("heading",{name:"Duplicated rocket",exact:true}).waitFor();
    await page.getByRole("button",{name:"Inspect sample"}).click();
    const edited=await waitForCase("/api/analyze",()=>page.getByRole("button",{name:"Run analysis"}).click());
    assert.equal(edited.known_edit.kind,"copy-move");
    assert.ok(edited.fusion.highlight_pixels>0 && edited.fusion.highlight_model);
    const copyComparison=page.getByRole("region",{name:"Copy before and after"});
    await copyComparison.getByText("Pasted rocket",{exact:true}).waitFor();
    const copyHeatmap=copyComparison.getByRole("img",{name:"Combined detector evidence",exact:true});
    await copyHeatmap.evaluate(img=>img.decode());
    assert.equal(await copyHeatmap.getAttribute("src"),edited.maps.fusion);
    assert.deepEqual(edited.known_edit.copy_regions,{source:[279,111,94,270],destination:[467,111,94,270]});
    if (process.env.CAPTURE_COPY_COMPARISON) {
      await copyComparison.evaluate(section=>Promise.all([...section.querySelectorAll("img")].map(img=>img.decode())));
      await copyComparison.screenshot({path:process.env.CAPTURE_COPY_COMPARISON});
    }
    await page.getByRole("heading",{name:"Combined evidence colors"}).waitFor();
    await page.getByRole("button",{name:"Set overlay opacity to 50%"}).click();
    assert.equal(await page.getByRole("slider",{name:/overlay opacity/i}).inputValue(),"50");
    await page.getByRole("button",{name:"Set overlay opacity to 100%"}).click();
    if (process.env.CAPTURE_OVERLAY_GUIDE) {
      await page.waitForFunction(()=>document.querySelector(".an-layer")?.naturalWidth>0);
      await page.getByRole("region",{name:"Image comparison",exact:true}).screenshot({path:process.env.CAPTURE_OVERLAY_GUIDE});
    }
    await page.getByRole("button",{name:"Show known edit mask"}).click();
    assert.equal(await page.getByLabel("Evidence layer").inputValue(),"ground_truth");
    assert.equal(Number(await page.getByLabel("Original and evidence split position").inputValue()),50);
    await page.getByText("Outside mask",{exact:true}).waitFor();
    await page.waitForFunction(()=>document.querySelector(".an-layer")?.naturalWidth>0);
    await page.getByRole("button",{name:"Switch to light theme"}).click();
    assert.equal(await page.locator("html").getAttribute("data-theme"),"light");
    await page.setViewportSize({width:390,height:844});
    await page.getByRole("button",{name:"Open navigation"}).click();
    await nav("Overview");
    await page.getByRole("heading",{name:"Workspace overview"}).waitFor();
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth+1),"Mobile page overflows horizontally");
    await page.getByRole("button",{name:"Preview Elevator mirror selfie"}).click();
    await page.getByRole("button",{name:"Inspect sample"}).click();
    const signed = await waitForCase("/api/analyze",()=>page.getByRole("button",{name:"Run analysis"}).click());
    assert.equal(signed.ai_origin.status,"verified_ai");
    await page.getByText("OpenAI Media Service",{exact:true}).waitFor();
    await page.getByText("ChatGPT",{exact:true}).waitFor();
    await page.getByText("No colored marks in this view").waitFor();
    assert.equal(await page.getByRole("slider",{name:/overlay opacity/i}).count(),0);
    if (process.env.CAPTURE_AI_PROOF) {
      await page.getByRole("img",{name:"Uploaded image",exact:true}).evaluate(img=>img.decode());
      await page.screenshot({path:process.env.CAPTURE_AI_PROOF});
    }
    await page.emulateMedia({reducedMotion:"reduce"});
    for(const width of [320,390,768,1024,1440]) {
      await page.setViewportSize({width,height:900});
      for(const route of ["overview","analyze","copy","forensic","simulator","benchmark","reports"]) {
        await page.evaluate(r=>{location.hash=r;},route);
        await page.locator("nav a[aria-current='page'][href='#"+route+"']").waitFor({state:"attached"});
        await page.locator("main h1").first().waitFor();
        assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),route+" overflow at "+width);
      }
    }
    console.log("PASS: responsive layouts from 320 to 1440 px with reduced motion enabled.");
    assert.deepEqual(errors,[]);
    console.log("PASS: overview, seven pages, sample analysis, PNG upload, overlays, persisted active case, simulation, benchmark view, PDF download, deletion, theme and mobile navigation.");
  } finally {
    for(const id of created) await page.request.delete(base+"/api/analysis/"+id);
    await browser.close();
  }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
