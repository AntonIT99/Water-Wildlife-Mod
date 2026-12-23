package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Brook trout, Bachsaibling, omble de fontaine. A char of cold streams with white edges on its fins. */
public class BrookTrout extends WildFish
{
    public BrookTrout(EntityType<? extends BrookTrout> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BROOK_TROUT;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.brook_trout.";
    }
}
