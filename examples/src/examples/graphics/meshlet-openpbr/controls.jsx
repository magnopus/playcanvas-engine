import {
    BindingTwoWay,
    BooleanInput,
    Label,
    LabelGroup,
    Panel,
    SelectInput,
    SliderInput
} from '@playcanvas/pcui/react';
import { useEffect, useState } from 'react';

/**
 * @param {object} props - Control panel properties.
 * @param {import('@playcanvas/observer').Observer} props.observer - Example state.
 * @returns {import('react').ReactElement} The control panel.
 */
export function Controls({ observer }) {
    const [sdr, setSdr] = useState(observer.get('data.output') === 'SDR');
    useEffect(() => {
        const update = () => setSdr(observer.get('data.output') === 'SDR');
        const ready = observer.on('data:set', update);
        const changed = observer.on('data.output:set', update);
        update();
        return () => {
            ready.unbind();
            changed.unbind();
        };
    }, [observer]);
    const names = [
        'Main',
        'Main close-up',
        'Scissors',
        'Plane overhead',
        'Paintbrushes',
        'Plane front',
        'Meet MAT and tube',
        'MAT and jar',
        'OpenPBR title (fitted)'
    ];
    return (
        <Panel headerText='Shader Playground'>
            <LabelGroup text='Camera'>
                <SelectInput
                    type='string'
                    binding={new BindingTwoWay()}
                    link={{ observer, path: 'data.shot' }}
                    options={names.map((name, i) => ({ v: String(i + 1), t: name }))}
                />
            </LabelGroup>
            <LabelGroup text='Output'>
                <Label
                    binding={new BindingTwoWay()}
                    link={{ observer, path: 'data.output' }}
                    value={observer.get('data.output')}
                />
            </LabelGroup>
            <LabelGroup text='SDR preset'>
                <SelectInput
                    type='string'
                    enabled={sdr}
                    binding={new BindingTwoWay()}
                    link={{ observer, path: 'data.tone' }}
                    options={[
                        { v: 'agx', t: 'AgX' },
                        { v: 'punchy', t: 'AgX Punchy' },
                        { v: 'aces', t: 'ACES fitted' }
                    ]}
                />
            </LabelGroup>
            <LabelGroup text='Exposure'>
                <SliderInput
                    binding={new BindingTwoWay()}
                    link={{ observer, path: 'data.exposure' }}
                    min={0.1}
                    max={4}
                    precision={2}
                />
            </LabelGroup>
            <LabelGroup text='Bloom'>
                <SliderInput
                    binding={new BindingTwoWay()}
                    link={{ observer, path: 'data.bloom' }}
                    min={0}
                    max={0.1}
                    precision={3}
                />
            </LabelGroup>
            <LabelGroup text='Bloom threshold'>
                <SliderInput
                    binding={new BindingTwoWay()}
                    link={{ observer, path: 'data.bloomThreshold' }}
                    min={0}
                    max={16}
                    precision={2}
                />
            </LabelGroup>
            <LabelGroup text='Chromatic aberration'>
                <SliderInput
                    binding={new BindingTwoWay()}
                    link={{ observer, path: 'data.fringing' }}
                    min={0}
                    max={10}
                    precision={1}
                />
            </LabelGroup>
            <LabelGroup text='Sky intensity'>
                <SliderInput
                    binding={new BindingTwoWay()}
                    link={{ observer, path: 'data.skyboxIntensity' }}
                    min={0}
                    max={2}
                    precision={2}
                />
            </LabelGroup>
            <LabelGroup text='Sky occlusion'>
                <SliderInput
                    binding={new BindingTwoWay()}
                    link={{ observer, path: 'data.sky' }}
                    min={0}
                    max={1}
                    precision={2}
                />
            </LabelGroup>
            <LabelGroup text='Meshlet colours'>
                <BooleanInput
                    type='toggle'
                    binding={new BindingTwoWay()}
                    link={{ observer, path: 'data.clusters' }}
                />
            </LabelGroup>
        </Panel>
    );
}
