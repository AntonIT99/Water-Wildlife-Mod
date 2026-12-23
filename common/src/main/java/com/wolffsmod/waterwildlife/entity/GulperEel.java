package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Gulper eel or pelican eel, Pelikanaal, grandgousier pélican. All mouth and tail. */
public class GulperEel extends WildFish
{
    public GulperEel(EntityType<? extends GulperEel> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GULPER_EEL;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.gulper_eel.";
    }
}
