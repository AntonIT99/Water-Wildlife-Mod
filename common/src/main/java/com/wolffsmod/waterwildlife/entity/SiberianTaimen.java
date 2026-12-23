package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Siberian taimen, Taimen, taïmen. The largest relative of the trout, a hunter of Siberian rivers. */
public class SiberianTaimen extends WildFish
{
    public SiberianTaimen(EntityType<? extends SiberianTaimen> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SIBERIAN_TAIMEN;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.siberian_taimen.";
    }
}
