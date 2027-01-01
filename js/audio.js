/**
 * audio.js - Procedural Web Audio Sound Bank for Tactile Wooden Gomoku Stones & UI Feedback
 * Zero external MP3 files needed — crisp authentic kaya-wood stone clack!
 */
(function (root) {
  'use strict';

  class GomokuAudio {
    constructor() {
      this.ctx = null;
      this.muted = false;
      this._warmed = false;
    }

    // Call inside a real user gesture (touchstart / pointerdown / click) to unlock iOS/Android audio.
    unlock() {
      try {
        const AC = root.AudioContext || root.webkitAudioContext;
        if (!AC) return null;
        if (!this.ctx) this.ctx = new AC();
        const ctx = this.ctx;
        if (!this._warmed) {
          // Silent 1-sample buffer wakes WebKit's audio pipeline.
          const b = ctx.createBuffer(1, 1, 22050);
          const src = ctx.createBufferSource();
          src.buffer = b;
          src.connect(ctx.destination);
          src.start(0);
          this._warmed = true;
        }
        if (ctx.state === 'suspended') ctx.resume().catch(() => {});
        return ctx;
      } catch (e) {
        return null;
      }
    }

    ensure() {
      if (this.muted) return null;
      return this.unlock();
    }

    // Runs a sound recipe even if the AudioContext was suspended and needs async resume.
    _run(recipe) {
      if (this.muted) return;
      let ctx = this.ensure();
      if (!ctx) return;
      const fire = () => {
        if (this.muted) return;
        const c = this.ctx;
        if (!c || c.state !== 'running') return;
        try { recipe(c); } catch (e) {}
      };
      if (ctx.state === 'running') {
        fire();
      } else {
        ctx.resume().then(fire).catch(() => {});
      }
    }

    playStone(isBlack) {
      this._run((ctx) => {
      const now = ctx.currentTime;

      // 1. Short filtered noise burst (stone-on-wood impact click)
      const bufLen = Math.floor(ctx.sampleRate * 0.035);
      const buf = ctx.createBuffer(1, bufLen, ctx.sampleRate);
      const data = buf.getChannelData(0);
      for (let i = 0; i < bufLen; i++) {
        const env = Math.exp(-i / (ctx.sampleRate * 0.0055));
        data[i] = (Math.random() * 2 - 1) * env;
      }
      const noise = ctx.createBufferSource();
      noise.buffer = buf;

      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.setValueAtTime(isBlack ? 1150 : 1420, now);
      bp.Q.setValueAtTime(2.6, now);

      const nGain = ctx.createGain();
      nGain.gain.setValueAtTime(0.42, now);
      nGain.gain.exponentialRampToValueAtTime(0.001, now + 0.035);

      noise.connect(bp);
      bp.connect(nGain);
      nGain.connect(ctx.destination);
      noise.start(now);

      // 2. Warm wooden board resonance thud
      const osc = ctx.createOscillator();
      osc.type = 'triangle';
      const baseFreq = isBlack ? 210 : 255;
      osc.frequency.setValueAtTime(baseFreq, now);
      osc.frequency.exponentialRampToValueAtTime(88, now + 0.055);

      const oGain = ctx.createGain();
      oGain.gain.setValueAtTime(0.28, now);
      oGain.gain.exponentialRampToValueAtTime(0.001, now + 0.065);

      osc.connect(oGain);
      oGain.connect(ctx.destination);
      osc.start(now);
      osc.stop(now + 0.07);
      });
    }

    playWin(playerWon) {
      this._run((ctx) => {
      const now = ctx.currentTime;
      const notes = playerWon ? [523.25, 659.25, 783.99, 1046.5] : [440, 392, 349.23, 293.66];
      notes.forEach((freq, idx) => {
        const osc = ctx.createOscillator();
        const g = ctx.createGain();
        osc.type = 'sine';
        const t = now + idx * 0.11;
        osc.frequency.setValueAtTime(freq, t);
        g.gain.setValueAtTime(0.001, t);
        g.gain.linearRampToValueAtTime(0.16, t + 0.02);
        g.gain.exponentialRampToValueAtTime(0.001, t + 0.42);
        osc.connect(g);
        g.connect(ctx.destination);
        osc.start(t);
        osc.stop(t + 0.44);
      });
      });
    }

    playTick() {
      this._run((ctx) => {
      const now = ctx.currentTime;
      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(660, now);
      g.gain.setValueAtTime(0.06, now);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.04);
      osc.connect(g);
      g.connect(ctx.destination);
      osc.start(now);
      osc.stop(now + 0.045);
      });
    }
  }

  root.GomokuAudio = GomokuAudio;
})(typeof self !== 'undefined' ? self : globalThis);
