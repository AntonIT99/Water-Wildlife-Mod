package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Tautog, Tautog, tautogue noir. A heavy wrasse of the cool Atlantic that crushes mussels and sleeps in crevices. */
public class Tautog extends WildFish
{
    public Tautog(EntityType<? extends Tautog> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.TAUTOG;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.tautog.";
    }
}
