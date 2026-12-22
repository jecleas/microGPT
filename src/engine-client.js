// Starts the engine in a Web Worker made from a Blob URL, or on this thread if the
// page's security policy blocks workers. `engineModule` is the function that
// build.py wraps around the engine code; its source text becomes the worker.

export async function startEngine(engineModule, onMessage) {
  const worker = await startWorker(engineModule);
  if (worker) {
    worker.onmessage = (event) => onMessage(event.data);
    worker.onerror = () => onMessage({ type: "error", message: "The model stopped unexpectedly. It may have run out of memory." });
    return {
      threaded: true,
      post: (message, transfer = []) => worker.postMessage(message, transfer),
      close: () => { worker.onmessage = worker.onerror = null; worker.terminate(); },
    };
  }
  let open = true;
  const handle = engineModule().createHost((message) => { if (open) onMessage(message); });
  return {
    threaded: false,
    post: (message) => { handle(message); },
    close: () => { open = false; handle({ type: "close" }); },
  };
}

function startWorker(engineModule) {
  const source = `(${engineModule})().runWorker();`;
  return new Promise((resolve) => {
    let worker;
    let url;
    const settle = (result) => {
      clearTimeout(timer);
      if (url) URL.revokeObjectURL(url);
      if (!result && worker) worker.terminate();
      resolve(result);
    };
    const timer = setTimeout(() => settle(null), 5000);
    try {
      url = URL.createObjectURL(new Blob([source], { type: "text/javascript" }));
      worker = new Worker(url);
      worker.onmessage = () => settle(worker); // the worker says hello once it runs
      worker.onerror = (event) => { event.preventDefault(); settle(null); };
    } catch (error) {
      settle(null);
    }
  });
}
