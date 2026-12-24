package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Leopard shark, Leopardenhai, requin léopard. Small and harmless, in groups over the sand of shallow bays. */
public class LeopardShark extends WildFish
{
    public LeopardShark(EntityType<? extends LeopardShark> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.LEOPARD_SHARK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.leopard_shark.";
    }
}
