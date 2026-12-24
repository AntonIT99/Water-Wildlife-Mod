package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Allis shad, Maifisch, grande alose. A large herring that climbs the rivers in spring. */
public class AllisShad extends WildFish
{
    public AllisShad(EntityType<? extends AllisShad> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ALLIS_SHAD;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.allis_shad.";
    }
}
