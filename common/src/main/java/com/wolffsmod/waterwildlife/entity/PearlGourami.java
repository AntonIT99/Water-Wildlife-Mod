package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Pearl gourami, Mosaikfadenfisch, gourami perlé. A lace of pearly dots; the male has an orange breast. */
public class PearlGourami extends WildFish
{
    public PearlGourami(EntityType<? extends PearlGourami> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PEARL_GOURAMI;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.pearl_gourami.";
    }
}
