package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Australian bass, Australischer Barsch, bar australien. Goes down to the estuaries to spawn. */
public class AustralianBass extends WildFish
{
    public AustralianBass(EntityType<? extends AustralianBass> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.AUSTRALIAN_BASS;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.australian_bass.";
    }
}
