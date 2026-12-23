package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Port Jackson shark, Port-Jackson-Stierkopfhai, requin dormeur taureau. Sleeps in caves by day and cracks sea urchins at night. */
public class PortJacksonShark extends WildFish
{
    public PortJacksonShark(EntityType<? extends PortJacksonShark> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PORT_JACKSON_SHARK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.port_jackson_shark.";
    }
}
