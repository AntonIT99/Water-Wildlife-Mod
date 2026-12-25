package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Red bandfish, Roter Bandfisch, cépole rougeâtre. An orange ribbon that stands in a burrow of its own in the mud. */
public class RedBandfish extends WildFish
{
    public RedBandfish(EntityType<? extends RedBandfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.RED_BANDFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.red_bandfish.";
    }
}
