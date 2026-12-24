package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Bluespotted ribbontail ray, Blaupunktrochen, pastenague queue à ruban. Hides under coral by day and follows the tide at night. */
public class BluespottedRibbontailRay extends WildFish
{
    public BluespottedRibbontailRay(EntityType<? extends BluespottedRibbontailRay> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLUESPOTTED_RIBBONTAIL_RAY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.bluespotted_ribbontail_ray.";
    }
}
