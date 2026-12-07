import './styles.css';
import { App } from './ui/app';

const root = document.getElementById('app')!;
const app = new App(root);
app.start().catch((err) => {
  console.error(err);
  root.textContent = `Something went wrong while starting slapp: ${err instanceof Error ? err.message : err}`;
});
