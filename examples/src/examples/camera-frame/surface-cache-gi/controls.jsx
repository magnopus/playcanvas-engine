import {
    BindingTwoWay,
    BooleanInput,
    LabelGroup,
    Panel,
    SelectInput,
    SliderInput
} from '@playcanvas/pcui/react';
import { useEffect, useState } from 'react';

import { TONEMAP_ACES, TONEMAP_AGX, TONEMAP_LINEAR } from 'playcanvas';

/**
 * @import { Observer } from '@playcanvas/observer'
 * @import { ReactElement } from 'react'
 */

/**
 * @param {{ observer: Observer }} props - The control panel props.
 * @returns {ReactElement} The control panel.
 */
export function Controls({ observer }) {
    // known once the example created its device
    const [hdrSupported, setHdrSupported] = useState(observer.get('data.hdrSupported') ?? false);

    useEffect(() => {
        const update = () => setHdrSupported(observer.get('data.hdrSupported') ?? false);
        const event = observer.on('*:set', update);
        update();
        return () => event.unbind();
    }, [observer]);

    return (
        <>
            <Panel headerText='Scene'>
                <LabelGroup text='Scene'>
                    <SelectInput
                        binding={new BindingTwoWay()}
                        link={{ observer, path: 'data.scene' }}
                        type='string'
                        options={[
                            { v: 'room', t: 'Room' },
                            { v: 'gallery', t: 'Gallery (emissive)' },
                            { v: 'atrium', t: 'Atrium' },
                            { v: 'tunnel', t: 'Tunnel' },
                            { v: 'bistro', t: 'Bistro (local asset)' },
                            { v: 'bistro-meshlets', t: 'Bistro, meshlets (local asset)' },
                            { v: 'sponza-meshlets', t: 'Sponza, meshlets (local asset)' }
                        ]}
                    />
                </LabelGroup>
                <LabelGroup text='Time of Day'>
                    <SliderInput
                        binding={new BindingTwoWay()}
                        link={{ observer, path: 'data.timeOfDay' }}
                        min={5}
                        max={19}
                        precision={1}
                    />
                </LabelGroup>
                <LabelGroup text={hdrSupported ? 'HDR' : 'HDR (n/a)'}>
                    <BooleanInput
                        type='toggle'
                        enabled={hdrSupported}
                        binding={new BindingTwoWay()}
                        link={{ observer, path: 'data.hdr' }}
                    />
                </LabelGroup>
                <LabelGroup text='Tonemapping'>
                    <SelectInput
                        binding={new BindingTwoWay()}
                        link={{ observer, path: 'data.tonemapping' }}
                        type='number'
                        options={[
                            { v: TONEMAP_AGX, t: 'AgX' },
                            { v: TONEMAP_ACES, t: 'ACES' },
                            { v: TONEMAP_LINEAR, t: 'Linear' }
                        ]}
                    />
                </LabelGroup>
                <LabelGroup text='Exposure'>
                    <SliderInput
                        binding={new BindingTwoWay()}
                        link={{ observer, path: 'data.exposure' }}
                        min={0.25}
                        max={4}
                        precision={2}
                    />
                </LabelGroup>
                <LabelGroup text='Auto Exposure'>
                    <BooleanInput
                        type='toggle'
                        binding={new BindingTwoWay()}
                        link={{ observer, path: 'data.autoExposure' }}
                    />
                </LabelGroup>
                <LabelGroup text='Lights'>
                    <BooleanInput
                        type='toggle'
                        binding={new BindingTwoWay()}
                        link={{ observer, path: 'data.lights' }}
                    />
                </LabelGroup>
                <LabelGroup text='Lamps'>
                    <SliderInput
                        binding={new BindingTwoWay()}
                        link={{ observer, path: 'data.lamps' }}
                        min={0}
                        max={10}
                        precision={2}
                    />
                </LabelGroup>
                <LabelGroup text='Flashlight'>
                    <BooleanInput
                        type='toggle'
                        binding={new BindingTwoWay()}
                        link={{ observer, path: 'data.flashlight' }}
                    />
                </LabelGroup>
                <LabelGroup text='Animate'>
                    <BooleanInput
                        type='toggle'
                        binding={new BindingTwoWay()}
                        link={{ observer, path: 'data.animate' }}
                    />
                </LabelGroup>
            </Panel>
            <Panel headerText='Surface Cache GI (WebGPU)'>
                <LabelGroup text='Enabled'>
                    <BooleanInput
                        type='toggle'
                        binding={new BindingTwoWay()}
                        link={{ observer, path: 'data.enabled' }}
                    />
                </LabelGroup>
                <LabelGroup text='Debug View'>
                    <SelectInput
                        binding={new BindingTwoWay()}
                        link={{ observer, path: 'data.debugMode' }}
                        type='string'
                        options={[
                            { v: 'none', t: 'None' },
                            { v: 'patches', t: 'Patches' },
                            { v: 'irradiance', t: 'Patch Irradiance' },
                            { v: 'screen', t: 'Screen Irradiance' },
                            { v: 'albedo', t: 'Ray Traced Scene' },
                            { v: 'cascades', t: 'Cascades' },
                            { v: 'history', t: 'History' }
                        ]}
                    />
                </LabelGroup>
                <LabelGroup text='Intensity'>
                    <SliderInput
                        binding={new BindingTwoWay()}
                        link={{ observer, path: 'data.intensity' }}
                        min={0}
                        max={3}
                        precision={2}
                    />
                </LabelGroup>
                <LabelGroup text='Bounce'>
                    <SliderInput
                        binding={new BindingTwoWay()}
                        link={{ observer, path: 'data.bounce' }}
                        min={0}
                        max={1}
                        precision={2}
                    />
                </LabelGroup>
                <LabelGroup text='Bounce Patches'>
                    <BooleanInput
                        type='toggle'
                        binding={new BindingTwoWay()}
                        link={{ observer, path: 'data.bounceAllocation' }}
                    />
                </LabelGroup>
                <LabelGroup text='Patch Size'>
                    <SliderInput
                        binding={new BindingTwoWay()}
                        link={{ observer, path: 'data.patchSize' }}
                        min={0.05}
                        max={1}
                        precision={2}
                    />
                </LabelGroup>
                <LabelGroup text='Rays / Patch'>
                    <SliderInput
                        binding={new BindingTwoWay()}
                        link={{ observer, path: 'data.rays' }}
                        min={1}
                        max={32}
                        precision={0}
                    />
                </LabelGroup>
                <LabelGroup text='Aim Rays'>
                    <BooleanInput
                        type='toggle'
                        binding={new BindingTwoWay()}
                        link={{ observer, path: 'data.guiding' }}
                    />
                </LabelGroup>
                <LabelGroup text='History'>
                    <SliderInput
                        binding={new BindingTwoWay()}
                        link={{ observer, path: 'data.history' }}
                        min={8}
                        max={512}
                        precision={0}
                    />
                </LabelGroup>
                <LabelGroup text='Downsample'>
                    <SliderInput
                        binding={new BindingTwoWay()}
                        link={{ observer, path: 'data.downsample' }}
                        min={1}
                        max={8}
                        precision={0}
                    />
                </LabelGroup>
                <LabelGroup text='Denoise Passes'>
                    <SliderInput
                        binding={new BindingTwoWay()}
                        link={{ observer, path: 'data.denoiseSteps' }}
                        min={0}
                        max={4}
                        precision={0}
                    />
                </LabelGroup>
            </Panel>
        </>
    );
}
