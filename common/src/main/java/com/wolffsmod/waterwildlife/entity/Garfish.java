package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Garfish, Hornhecht, orphie. A needle that hunts small fish right below the surface. */
public class Garfish extends WildFish
{
    public Garfish(EntityType<? extends Garfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GARFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.garfish.";
    }
}
