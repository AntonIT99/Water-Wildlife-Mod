package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Atlantic menhaden, Menhaden, menhaden atlantique. Filters plankton in dense shoals, and feeds nearly every hunter of its coast. */
public class AtlanticMenhaden extends WildFish
{
    public AtlanticMenhaden(EntityType<? extends AtlanticMenhaden> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ATLANTIC_MENHADEN;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.atlantic_menhaden.";
    }
}
