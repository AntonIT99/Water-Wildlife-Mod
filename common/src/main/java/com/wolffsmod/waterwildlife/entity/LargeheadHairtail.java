package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Largehead hairtail, Degenfisch, poisson-sabre. A ribbon of silver with fangs and no tail fin. */
public class LargeheadHairtail extends WildFish
{
    public LargeheadHairtail(EntityType<? extends LargeheadHairtail> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.LARGEHEAD_HAIRTAIL;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.largehead_hairtail.";
    }
}
