import { expect } from 'chai';
import { restore, spy, stub } from 'sinon';

import { ImgParser } from '../../../src/framework/parsers/texture/img.js';
import { http } from '../../../src/platform/net/http.js';
import { jsdomSetup, jsdomTeardown } from '../../jsdom.mjs';

describe('ImgParser', function () {
    let image;

    beforeEach(function () {
        jsdomSetup();
        image = {
            set src(value) {
                this.url = value;
                this.modeAtRequest = this.crossOrigin;
            },
            get src() {
                return this.url;
            }
        };
        stub(global, 'Image').callsFake(function () {
            return image;
        });
    });

    afterEach(function () {
        restore();
        http.withCredentials = false;
        jsdomTeardown();
    });

    const load = (url, prefix = '', options) => {
        const parser = new ImgParser({ prefix }, { supportsImageBitmap: false });
        parser.handler = { maxRetries: 0 };
        const asset = options ? { options, fire() {} } : undefined;
        parser.load({ load: url, original: url }, () => {}, asset);
    };

    it('uses anonymous mode when the credentials callback rejects an image', function () {
        const decide = spy(() => false);
        http.withCredentials = decide;

        load('https://other.example/image.png');

        expect(decide.calledOnceWithExactly('https://other.example/image.png')).to.equal(true);
        expect(image.modeAtRequest).to.equal('anonymous');
    });

    it('uses anonymous mode for rejected relative URLs', function () {
        http.withCredentials = () => false;

        load('/image.png');

        expect(image.modeAtRequest).to.equal('anonymous');
    });

    it('uses credentials when the callback accepts an image', function () {
        http.withCredentials = () => true;

        load('https://other.example/image.png');

        expect(image.modeAtRequest).to.equal('use-credentials');
    });

    it('preserves an explicit image mode when the callback rejects an image', function () {
        http.withCredentials = () => false;

        load('https://other.example/image.png', '', { crossOrigin: 'use-credentials' });

        expect(image.modeAtRequest).to.equal('use-credentials');
    });

    it('preserves the registry prefix image mode', function () {
        http.withCredentials = () => false;

        load('https://other.example/image.png', 'https://other.example/');

        expect(image.modeAtRequest).to.equal('anonymous');
    });

    it('preserves the default image mode for boolean false', function () {
        http.withCredentials = false;

        load('https://other.example/image.png');

        expect(image.modeAtRequest).to.equal(undefined);
    });

    it('uses credentials for boolean true', function () {
        http.withCredentials = true;

        load('https://other.example/image.png');

        expect(image.modeAtRequest).to.equal('use-credentials');
    });
});
