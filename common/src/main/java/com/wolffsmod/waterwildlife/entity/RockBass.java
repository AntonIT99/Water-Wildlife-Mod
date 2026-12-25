package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Rock bass, Steinbarsch, crapet de roche. A sunfish with red eyes. */
public class RockBass extends WildFish
{
    public RockBass(EntityType<? extends RockBass> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ROCK_BASS;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.rock_bass.";
    }
}
