/**
 * audio.js - Procedural Web Audio + embedded WAV fallback for iOS/WeChat/Android.
 * Stone clacks work reliably after the first tap, including AI moves without a gesture.
 */
(function (root) {
  'use strict';

  var STONE_WAV_BLACK = "data:audio/wav;base64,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";
  var STONE_WAV_WHITE = "data:audio/wav;base64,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";

  class GomokuAudio {
    constructor() {
      this.ctx = null;
      this.muted = false;
      this.volume = 0.85;
      this._warmed = false;
      this._html = null;
    }

    _getHtml() {
      if (!this._html) {
        this._html = new Audio();
        this._html.preload = 'auto';
        this._html.volume = 0.95;
      }
      return this._html;
    }

    // Must be called inside a real user gesture (touchstart / touchend / pointerdown / click).
    unlock() {
      var ctx = null;
      try {
        var AC = root.AudioContext || root.webkitAudioContext;
        if (AC) {
          if (!this.ctx) this.ctx = new AC();
          ctx = this.ctx;
          if (!this._warmed) {
            var b = ctx.createBuffer(1, 1, 22050);
            var src = ctx.createBufferSource();
            src.buffer = b;
            src.connect(ctx.destination);
            src.start(0);
            this._warmed = true;
          }
          if (ctx.state === 'suspended' || ctx.state === 'interrupted') {
            var rp = ctx.resume();
            if (rp && rp.catch) rp.catch(function () {});
          }
        }
      } catch (e) {}
      return ctx;
    }

    setVolume(v) {
      v = Number(v);
      if (!isFinite(v)) return;
      this.volume = Math.max(0, Math.min(1, v));
      if (this._html) this._html.volume = this.volume;
    }

    ensure() {
      if (this.muted) return null;
      return this.unlock();
    }

    // Single reusable HTMLAudio element: once the human's first move unlocks it in a
    // real gesture, all later moves (including AI replies) can play it without a gesture.
    _htmlStone(isBlack) {
      try {
        if (typeof Audio === 'undefined') return false;
        var a = this._getHtml();
        var self = this;
        var src = isBlack ? STONE_WAV_BLACK : STONE_WAV_WHITE;
        if (a.getAttribute('data-src') !== src) {
          a.src = src;
          a.setAttribute('data-src', src);
        }
        a.currentTime = 0;
        a.volume = this.volume;
        var p = a.play();
        if (p && p.catch) {
          p.catch(function () {
            if (!self.muted && self.ctx && self.ctx.state === 'running') {
              self._playStoneWeb(self.ctx, isBlack);
            }
          });
        }
        return true;
      } catch (e) {
        return false;
      }
    }

    _playStoneWeb(ctx, isBlack) {
      var vol = this.volume;
      var now = ctx.currentTime + 0.015;
      try {
        // 1. Short filtered noise burst (stone-on-wood impact click)
        var bufLen = Math.floor(ctx.sampleRate * 0.045);
        var buf = ctx.createBuffer(1, bufLen, ctx.sampleRate);
        var data = buf.getChannelData(0);
        for (var i = 0; i < bufLen; i++) {
          var env = Math.exp(-i / (ctx.sampleRate * 0.007));
          data[i] = (Math.random() * 2 - 1) * env;
        }
        var noise = ctx.createBufferSource();
        noise.buffer = buf;
        var bp = ctx.createBiquadFilter();
        bp.type = 'bandpass';
        bp.frequency.setValueAtTime(isBlack ? 1050 : 1350, now);
        bp.Q.setValueAtTime(2.2, now);
        var nGain = ctx.createGain();
        nGain.gain.setValueAtTime(0.55 * vol, now);
        nGain.gain.exponentialRampToValueAtTime(0.001, now + 0.05);
        noise.connect(bp); bp.connect(nGain); nGain.connect(ctx.destination);
        noise.start(now);

        // 2. Warm wooden board resonance thud
        var osc = ctx.createOscillator();
        osc.type = 'triangle';
        var baseFreq = isBlack ? 190 : 235;
        osc.frequency.setValueAtTime(baseFreq, now);
        osc.frequency.exponentialRampToValueAtTime(85, now + 0.075);
        var oGain = ctx.createGain();
        oGain.gain.setValueAtTime(0.42 * vol, now);
        oGain.gain.exponentialRampToValueAtTime(0.001, now + 0.09);
        osc.connect(oGain); oGain.connect(ctx.destination);
        osc.start(now);
        osc.stop(now + 0.1);

        // 3. Bright clack transient
        var osc2 = ctx.createOscillator();
        osc2.type = 'sine';
        osc2.frequency.setValueAtTime(isBlack ? 980 : 1240, now);
        var cGain = ctx.createGain();
        cGain.gain.setValueAtTime(0.2 * vol, now);
        cGain.gain.exponentialRampToValueAtTime(0.001, now + 0.02);
        osc2.connect(cGain); cGain.connect(ctx.destination);
        osc2.start(now);
        osc2.stop(now + 0.025);
      } catch (e) {}
    }

    playStone(isBlack) {
      if (this.muted || this.volume <= 0.001) return;
      var ctx = this.unlock();
      // Primary path: embedded WAV through HTMLAudio (reliable in iOS WKWebView / WeChat).
      var ok = this._htmlStone(!!isBlack);
      // Fallback if HTMLAudio is unavailable: WebAudio when already running.
      if (!ok && ctx && ctx.state === 'running') this._playStoneWeb(ctx, isBlack);
    }

    _run(recipe) {
      if (this.muted || this.volume <= 0.001) return;
      var ctx = this.ensure();
      if (!ctx) return;
      var fire = function () {
        if (this.muted) return;
        var c = this.ctx;
        if (!c) return;
        try { recipe(c); } catch (e) {}
      }.bind(this);
      try {
        var p = ctx.resume ? ctx.resume() : null;
        if (p && p.then) {
          p.then(fire).catch(function () { fire(); });
        } else {
          fire();
        }
      } catch (e) {
        fire();
      }
    }

    playWin(playerWon) {
      var vol = this.volume;
      this._run(function (ctx) {
        var now = ctx.currentTime;
        var notes = playerWon ? [523.25, 659.25, 783.99, 1046.5] : [440, 392, 349.23, 293.66];
        notes.forEach(function (freq, idx) {
          var osc = ctx.createOscillator();
          var g = ctx.createGain();
          osc.type = 'sine';
          var t = now + idx * 0.11;
          osc.frequency.setValueAtTime(freq, t);
          g.gain.setValueAtTime(0.001, t);
          g.gain.linearRampToValueAtTime(0.16 * vol, t + 0.02);
          g.gain.exponentialRampToValueAtTime(0.001, t + 0.42);
          osc.connect(g); g.connect(ctx.destination);
          osc.start(t); osc.stop(t + 0.44);
        });
      });
    }

    playTick() {
      var vol = this.volume;
      this._run(function (ctx) {
        var now = ctx.currentTime;
        var osc = ctx.createOscillator();
        var g = ctx.createGain();
        osc.type = 'sine';
        osc.frequency.setValueAtTime(660, now);
        g.gain.setValueAtTime(0.06 * vol, now);
        g.gain.exponentialRampToValueAtTime(0.001, now + 0.04);
        osc.connect(g); g.connect(ctx.destination);
        osc.start(now); osc.stop(now + 0.045);
      });
    }
  }

  root.GomokuAudio = GomokuAudio;
})(typeof self !== 'undefined' ? self : globalThis);
