import { Database, HeartHandshake, Lock, Scale } from "lucide-react";
import { Card, LinkButton, PageHeader } from "../components/ui";

const BLOCKS = [
  {
    icon: Database,
    title: "The data",
    text: "The public \"PCOS without infertility\" dataset (Kottarathil, Kaggle): 541 patients from 10 hospitals in Kerala, India, with 41 clinical, lab, lifestyle and ultrasound inputs. Splits are fixed (378 train / 81 validation / 82 test) and verified by hash.",
  },
  {
    icon: Scale,
    title: "Responsible use",
    text: "Not a diagnostic device and not clinically validated. It was trained on one population and may not generalise. Some inputs are part of the diagnostic criteria, which can inflate apparent accuracy; the Research page measures this.",
  },
  {
    icon: Lock,
    title: "Your privacy",
    text: "Answers live in your browser tab and in server memory for your chat session only. They are never written to disk. Monitoring logs record only the outcome (label, probability, latency).",
  },
  {
    icon: HeartHandshake,
    title: "The assistant",
    text: "LFM3-1.7B by Liquid AI, fine-tuned with LoRA to call five project tools. It is instructed never to give medication advice, and every number it states comes from a tool call you can inspect.",
  },
];

export default function About() {
  return (
    <div className="mx-auto max-w-6xl px-4 py-10 sm:px-6 sm:py-14">
      <PageHeader eyebrow="About" title="About this project">
        OvaSense is an academic project that covers the full machine-learning lifecycle on one public dataset, from synthetic data to an agentic assistant.
      </PageHeader>
      <div className="grid gap-5 md:grid-cols-2">
        {BLOCKS.map((b) => (
          <Card key={b.title} className="p-6">
            <span className="grid h-11 w-11 place-items-center rounded-2xl bg-brand-100 text-brand-700 dark:bg-brand-500/20 dark:text-brand-200">
              <b.icon size={20} />
            </span>
            <h2 className="mt-4 text-lg font-bold text-ink">{b.title}</h2>
            <p className="mt-2 text-sm leading-relaxed text-ink-2">{b.text}</p>
          </Card>
        ))}
      </div>
      <div className="mt-10 flex flex-wrap gap-3">
        <LinkButton to="/assess">Start assessment</LinkButton>
        <LinkButton to="/research" variant="secondary">See the research</LinkButton>
      </div>
    </div>
  );
}
