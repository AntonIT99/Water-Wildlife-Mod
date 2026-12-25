package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Scalloped hammerhead, Bogenstirn-Hammerhai, requin-marteau halicorne. Gathers in schools round islands and seamounts. */
public class ScallopedHammerhead extends WildFish
{
    public ScallopedHammerhead(EntityType<? extends ScallopedHammerhead> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SCALLOPED_HAMMERHEAD;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.scalloped_hammerhead.";
    }
}
