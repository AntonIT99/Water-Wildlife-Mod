package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Australian salmon or kahawai, Australischer Lachs, saumon australien. No salmon at all, but a hunter of the surf. */
public class AustralianSalmon extends WildFish
{
    public AustralianSalmon(EntityType<? extends AustralianSalmon> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.AUSTRALIAN_SALMON;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.australian_salmon.";
    }
}
