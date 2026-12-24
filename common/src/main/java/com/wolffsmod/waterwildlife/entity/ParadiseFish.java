package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Paradise fish, Paradiesfisch, poisson de paradis. Breathes air and builds a nest of bubbles. */
public class ParadiseFish extends WildFish
{
    public ParadiseFish(EntityType<? extends ParadiseFish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PARADISE_FISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.paradise_fish.";
    }
}
