package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Haddock, Schellfisch, églefin. Small shoals that feed on the bottom. */
public class Haddock extends WildFish
{
    public Haddock(EntityType<? extends Haddock> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.HADDOCK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.haddock.";
    }
}
