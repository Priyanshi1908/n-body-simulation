import { App } from './app.ts';

// Boot
const app = new App();
app.init().catch(console.error);
