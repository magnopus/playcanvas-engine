import { expect } from 'chai';
import { restore, stub } from 'sinon';

import { MeshletRecordStore } from '../../../../src/framework/components/meshlet/meshlet-record-store.js';
import { http } from '../../../../src/platform/net/http.js';

describe('MeshletRecordStore', function () {

    const createGroup = (url) => {
        const resource = {
            primitives: [{}],
            recordsResident: true,
            releaseRecords() {
                this.recordsResident = false;
            }
        };
        const component = {
            _assetReference: { asset: { getFileUrl: () => url } },
            _effectiveFetchOptions: { credentials: 'include' }
        };
        return { resource, components: [component] };
    };

    let store;

    beforeEach(function () {
        // the requests stay in flight
        stub(http, 'get');
        store = new MeshletRecordStore(() => {});
    });

    afterEach(function () {
        store.destroy();
        restore();
    });

    it('keeps the records of a resource it cannot fetch them back for', function () {
        const group = createGroup(null);
        store.release(group);
        expect(group.resource.recordsResident).to.equal(true);
    });

    it('fetches released records back once', function () {
        const group = createGroup('a.glb');
        store.release(group);
        expect(group.resource.recordsResident).to.equal(false);
        store.restore(group);
        store.restore(group);
        expect(http.get.callCount).to.equal(1);
        expect(http.get.firstCall.args[0]).to.equal('a.glb');
        expect(http.get.firstCall.args[1].withCredentials).to.equal(true);
        expect(store.restoring).to.equal(true);
    });

    it('fetches the records of a resource which is placed again after it was not', function () {
        const group = createGroup('a.glb');
        store.release(group);
        store.retain(new Set());
        expect(store.sources.size).to.equal(0);
        store.restore(group);
        expect(http.get.callCount).to.equal(1);
        expect(store.isRestoring(group.resource)).to.equal(true);
        expect(store.sources.has(group.resource)).to.equal(true);
    });
});
