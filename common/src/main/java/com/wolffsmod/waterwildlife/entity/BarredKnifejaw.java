package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Barred knifejaw, Gestreifter Messerkiefer, bec-de-perroquet rayé. Cracks shells with a beak like that of a parrotfish. */
public class BarredKnifejaw extends WildFish
{
    public BarredKnifejaw(EntityType<? extends BarredKnifejaw> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BARRED_KNIFEJAW;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.barred_knifejaw.";
    }
}
