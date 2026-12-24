package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Hellbender, Schlammteufel, ménopome. North America's giant salamander, which breathes through the folds of its skin. */
public class Hellbender extends WildFish
{
    public Hellbender(EntityType<? extends Hellbender> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.HELLBENDER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.hellbender.";
    }
}
